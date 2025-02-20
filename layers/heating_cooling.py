import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import matplotlib.pyplot as plt

from layers.KAN import KANLinear

class HeatingCoolingLayer(nn.Module):
    def __init__(self, temp_grid_size=10, temp_grid_range=[-3,3], temp_spline_order=3):
        super(HeatingCoolingLayer, self).__init__()

        # Define KANLinear layers for each variable
        #self.temp_layer = KANLinear(in_features=1, out_features=1, grid_size=10, grid_range=[-2,4], spline_order=3) #changed from [-3,3], order from 1
        self.temp_layer = KANLinear(in_features=1, out_features=1, grid_size=temp_grid_size, grid_range=temp_grid_range, spline_order=temp_spline_order)
        self.irradiance_layer = KANLinear(in_features=1, out_features=1, grid_size=10, grid_range=[-3,3], spline_order=3)
        #self.internal_gain_layer = KANLinear(in_features=1, out_features=1, grid_size=10, grid_range=[-3,3], spline_order=3)

        # Combine the outputs of the three KANLinear layers
        self.combining_layer = nn.Linear(2, 1, bias= True)

        # Xavier initialization for the combining layer only
        for name, param in self.combining_layer.named_parameters():
            if 'bias' in name:
                nn.init.constant_(param, 0.0)
            elif 'weight' in name:
                nn.init.xavier_normal_(param)

    def forward(self, temp, irradiance):
        # Pass inputs through their respective KANLinear layers
        temp_out = self.temp_layer(temp)
        irradiance_out = self.irradiance_layer(irradiance)
        #internal_gain_out = self.internal_gain_layer(internal_gain)

        # Concatenate the outputs
        #combined_input = torch.cat((temp_out, irradiance_out, internal_gain_out), dim=-1)
        combined_input = torch.cat((temp_out, irradiance_out), dim=-1)

        # Pass the combined input through the linear combining layer
        output = self.combining_layer(combined_input)
        return output


class ProbabilisticGatedHeatingCoolingLayer(nn.Module):
    def __init__(self, occu_vector=[0, 1, 1, 1], nonoccu_off=False, temp_grid_size=10, temp_grid_range=[-3,3], temp_spline_order=3):
        super(ProbabilisticGatedHeatingCoolingLayer, self).__init__()

        # Define occupancy levels as a static property
        self.occupancy_levels = torch.tensor(occu_vector)
        self.num_occupied_levels = sum(self.occupancy_levels == 1)

        # Define two separate HeatingCoolingLayers for occupied and non-occupied hours
        self.occupied_layer = HeatingCoolingLayer(temp_grid_size, temp_grid_range, temp_spline_order)
        self.non_occupied_layer = HeatingCoolingLayer(temp_grid_size, temp_grid_range, temp_spline_order)
        self.nonoccu_off = nonoccu_off

    def forward(self, temp, irradiance):
        """
        Args:
        temp (torch.Tensor): Temperature input [batch_size, num_steps, 1]
        irradiance (torch.Tensor): Irradiance input [batch_size, num_steps, 1]
        """
        # Process data for both occupied and non-occupied scenarios
        occupied_output = self.occupied_layer(temp, irradiance)
        ### CHANGED!! To suit for the non-occu time switch off
        if self.nonoccu_off:  # If nonoccu_off is True, set non-occupied output to zeros
            non_occupied_output = torch.zeros_like(occupied_output)
        else:  # Otherwise, generate the non-occupied output normally
            non_occupied_output = self.non_occupied_layer(temp, irradiance)

        # Expand occupied output to match the number of occupied levels
        occupied_output_expanded = occupied_output.expand(*occupied_output.shape[:-1], self.num_occupied_levels)

        # Stack non-occupied and occupied outputs
        output = torch.cat([non_occupied_output, occupied_output_expanded], dim=-1)

        return output



def plot_spline_layer(spline_layer, num_points=100, df=None, x_col=None, y_col=None):
    """
    Plot the spline layer output and ground truth data.
    
    Args:
    spline_layer: The spline layer to visualize
    num_points (int): Number of points to use for plotting the spline curve
    df (pd.DataFrame): DataFrame containing ground truth data
    x_col (str): Name of the column in df for x-axis values
    y_col (str): Name of the column in df for y-axis values
    """
    grid = spline_layer.grid[0].cpu().numpy()  # Get grid points
    x_values = torch.linspace(grid[0], grid[-1], num_points).unsqueeze(1)  # Generate linspace in PyTorch
    y_values = spline_layer(x_values).detach().cpu().numpy()  # Evaluate spline layer

    plt.figure(figsize=(10, 6))
    
    # Plot spline curve
    plt.plot(x_values.cpu().numpy(), y_values, label='Spline Output', color='blue')
    
    # Plot ground truth data if provided
    if df is not None and x_col is not None and y_col is not None:
        plt.scatter(df[x_col], df[y_col], color='red', alpha=0.5, label='Ground Truth')

    plt.xlabel('x')
    plt.ylabel('f(x)')
    plt.title('Cubic Spline Layer Output with Ground Truth')
    plt.legend()
    plt.grid(True)
    plt.show()

def plot_occu_spline_layers(occupied_layer, non_occupied_layer, occu_bias, non_occu_bias, num_points=100, df=None, x_col=None, y_col=None, occupancy_col=None, occupancy_threshold=0.1):
    """
    Plot the occupied and non-occupied spline layer outputs and ground truth data.
    
    Args:
    occupied_layer: The occupied spline layer to visualize
    non_occupied_layer: The non-occupied spline layer to visualize
    num_points (int): Number of points to use for plotting the spline curves
    df (pd.DataFrame): DataFrame containing ground truth data
    x_col (str): Name of the column in df for x-axis values
    y_col (str): Name of the column in df for y-axis values
    occupancy_col (str): Name of the column in df for occupancy levels
    occupancy_threshold (float): Threshold to differentiate occupied and non-occupied hours
    """
    grid = occupied_layer.grid[0].cpu().numpy()  # Get grid points
    x_values = torch.linspace(grid[0], grid[-1], num_points).unsqueeze(1)  # Generate linspace in PyTorch
    
    # Evaluate both layers
    y_values_occupied = occupied_layer(x_values).detach().cpu().numpy() - occu_bias
    y_values_non_occupied = non_occupied_layer(x_values).detach().cpu().numpy() - non_occu_bias

    plt.figure(figsize=(12, 8))
    
    # Plot spline curves
    plt.plot(x_values.cpu().numpy(), y_values_occupied, label='Occupied Spline', color='red')
    plt.plot(x_values.cpu().numpy(), y_values_non_occupied, label='Non-Occupied Spline', color='blue')
    
    # Plot ground truth data if provided
    if df is not None and x_col is not None and y_col is not None and occupancy_col is not None:
        occupied_mask = df[occupancy_col] >= occupancy_threshold
        
        plt.scatter(df.loc[occupied_mask, x_col], df.loc[occupied_mask, y_col], 
                    color='orange', alpha=0.5, label='Ground Truth (Occupied)')
        plt.scatter(df.loc[~occupied_mask, x_col], df.loc[~occupied_mask, y_col], 
                    color='skyblue', alpha=0.3, label='Ground Truth (Non-Occupied)')

    plt.xlabel('x')
    plt.ylabel('f(x)')
    plt.title('Occupied vs Non-Occupied Spline Layer Outputs with Ground Truth')
    plt.legend()
    plt.grid(True)
    plt.show()
