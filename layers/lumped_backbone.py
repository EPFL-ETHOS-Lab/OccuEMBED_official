import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.positive_linear import PositiveLinear
from layers.heating_cooling import HeatingCoolingLayer, ProbabilisticGatedHeatingCoolingLayer
from layers.residual_mlp import MLP


class LoadDisagDecoder_backbone(nn.Module):
    def __init__(self, init_const_plug, init_const_lighting, occupancy_bins, hidden_dims=[64, 32], use_residual_sigma=True, temp_grid_size=10, temp_grid_range=[-3,3], temp_spline_order=1):
        super(LoadDisagDecoder_backbone, self).__init__()
        
        self.device = (
                torch.device("cuda") if torch.cuda.is_available()
                #else torch.device("mps") if torch.backends.mps.is_available()
                else torch.device("cpu")
                )
        
        self.use_residual_sigma = use_residual_sigma
        output_dim = 2 if use_residual_sigma else 1

        self.softplus = nn.Softplus()
        self.min_sigma = 1e-6  # Small number to ensure non-zero input to sqrt

        self.plugloads_layer = PositiveLinear(init_const_plug, add_bias=False).to(self.device)
        self.lighting_layer = PositiveLinear(init_const_lighting, add_bias=False).to(self.device)
        self.heating_cooling_layer = ProbabilisticGatedHeatingCoolingLayer(temp_grid_size=temp_grid_size, temp_grid_range=temp_grid_range, temp_spline_order=temp_spline_order).to(self.device)
        #self.heating_cooling_layer = HeatingCoolingLayer().to(self.device)

        # Define occupancy level vectors
        self.plugloads_vector = torch.tensor(occupancy_bins, dtype=torch.float32).to(self.device)
        self.lighting_vector = torch.tensor([0 if i == 0 else 1 for i in occupancy_bins], dtype=torch.float32).to(self.device)

        # Define sigma vectors for occupancy rates
        self.plugloads_sigma_vector = self.define_occu_sigma_vector(occupancy_bins)
        self.lighting_sigma_vector = self.define_occu_sigma_vector(occupancy_bins)

        # MLP initialization
        input_dim = 3 * len(occupancy_bins) + 4  # mu_levels * 2 + heating/cooling load +  Temp + irradiance + hour + day
        self.residual_mlp = MLP(input_dim, hidden_dims, output_dim=output_dim).to(self.device)

    def define_occu_sigma_vector(self, occupancy_bins):
        sigma_vector = torch.tensor([self.approximate_sigma(occupancy_bins, i) for i in range(len(occupancy_bins))], dtype=torch.float32).to(self.device)
        return sigma_vector

    def approximate_sigma(self, occupancy_bins, index):
        if index == 0 or index == len(occupancy_bins) - 1:
            return 0.01
        else:
            a = occupancy_bins[index - 1]
            b = occupancy_bins[index + 1]
            variance = (b - a)**2 / 12
            sigma = torch.sqrt(torch.tensor(variance, dtype=torch.float32))
            return sigma

    def forward(self, occupancy_probs, other_feature_list): 
        '''
        Other feature list should be composed of [outdoor_temp, solar_irradiance, hour_of_day, day_types]
        '''

        # Calculate the installed capacities for plug loads and lighting
        occu_mu_vector_plug, occu_sigma_vector_plug = self.plugloads_layer(self.plugloads_vector, self.plugloads_sigma_vector)
        #print(occu_mu_vector_plug)
        occu_mu_vector_lighting, occu_sigma_vector_lighting = self.lighting_layer(self.lighting_vector, self.lighting_sigma_vector)
        #print(occu_mu_vector_lighting)

        # Prepare other attribute inputs
        for i in range(len(other_feature_list)):
            # Replicate additional features across the new samples dimension
            feature =  other_feature_list[i]
            other_feature_list[i] = feature.unsqueeze(-1) if feature.dim()==2 else feature

        # Heating/Cooling load
        outdoor_temp = other_feature_list[0] # order of features hardcoded
        outdoor_sol = other_feature_list[1] # order of features hardcoded
        #internal_gain = occu_mu.sum(dim=2).unsqueeze(2)
        
        #print(outdoor_temp.shape)
        # Check if the outdoor_temp includes a 'num_samples' dimension
        if outdoor_temp.dim() == 4: # outdoor temp is always included, so use it as indicator
        # Swap the last two dimensions if 'num_samples' is present
            outdoor_temp = outdoor_temp.transpose(-1, -2)
            outdoor_sol = outdoor_sol.transpose(-1, -2)
            #internal_gain = internal_gain.transpose(-1, -2)
        heating_cooling_mu = self.heating_cooling_layer(outdoor_temp, outdoor_sol)
        # If we swapped dimensions earlier, swap them back after processing
        if outdoor_temp.dim() == 4:
            heating_cooling_mu = heating_cooling_mu.transpose(-1, -2)
        #else:
            #print(heating_cooling_mu)
            
        #print(heating_cooling_mu.shape)
        occu_plh = torch.ones_like(occupancy_probs) #change to plh to update loss

        # Element-wise multiplication with occupancy probabilities
        if occupancy_probs.dim() == 3: # a nasty way to check if it's for normal loss calculation or all sample evaluation
            occu_mu_plug = occu_mu_vector_plug.unsqueeze(0).unsqueeze(0) * occu_plh
            occu_mu_lighting = occu_mu_vector_lighting.unsqueeze(0).unsqueeze(0) * occu_plh
            heating_cooling_mu_occu = heating_cooling_mu * occu_plh
            #print(occu_mu_plug+occu_mu_lighting)
            occu_sigma_plug = occu_sigma_vector_plug.unsqueeze(0).unsqueeze(0) * occu_plh
            occu_sigma_lighting = occu_sigma_vector_lighting.unsqueeze(0).unsqueeze(0) * occu_plh
        elif occupancy_probs.dim() == 4:
            occu_mu_plug = occu_mu_vector_plug.unsqueeze(0).unsqueeze(0).unsqueeze(-1) * occu_plh
            occu_mu_lighting = occu_mu_vector_lighting.unsqueeze(0).unsqueeze(0).unsqueeze(-1) * occu_plh
            heating_cooling_mu_occu = heating_cooling_mu * occupancy_probs
            occu_sigma_plug = occu_sigma_vector_plug.unsqueeze(0).unsqueeze(0).unsqueeze(-1) * occu_plh
            occu_sigma_lighting = occu_sigma_vector_lighting.unsqueeze(0).unsqueeze(0).unsqueeze(-1) * occu_plh
        else:    
            print("incorrect occupancy window shape")

        occu_mu = occu_mu_plug + occu_mu_lighting
        occu_sigma_plug_squared = occu_sigma_plug**2
        occu_sigma_lighting_squared = occu_sigma_lighting**2
        
        # Check for any NaNs or infinities
        if torch.isnan(occu_sigma_plug_squared).any() or torch.isinf(occu_sigma_plug_squared).any():
            print("NaN or Inf found in occu_sigma_plug_squared")
        if torch.isnan(occu_sigma_lighting_squared).any() or torch.isinf(occu_sigma_lighting_squared).any():
            print("NaN or Inf found in occu_sigma_lighting_squared")
        
        # Calculate occu_sigma safely
        occu_sigma = torch.sqrt(occu_sigma_plug_squared + occu_sigma_lighting_squared + self.min_sigma)
        
        mlp_input = torch.cat([occu_mu_plug, occu_mu_lighting, heating_cooling_mu]+other_feature_list, dim=2) #[batch_size, num_steps, num_channel/dim, num_samples if applicable]
        if mlp_input.dim()==4:
            mlp_input = mlp_input.transpose(-1, -2)
        res_output = self.residual_mlp(mlp_input)
        res_mu = res_output[..., :1]  # First part for mean
        res_sigma = self.softplus(res_output[..., 1:]) if self.use_residual_sigma else None # Ensure non-negativity for sigma
        if mlp_input.dim()==4:
            res_mu = res_mu.transpose(-1, -2)
            res_sigma = res_sigma.transpose(-1, -2) if self.use_residual_sigma else None

        return occu_mu, occu_sigma, heating_cooling_mu_occu, res_mu, res_sigma, occupancy_probs

    def export_spline_equation(self):
        return self.heating_cooling_layer.export_spline_equation()