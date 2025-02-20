import torch.optim as optim
import torch.nn.functional as F
import torch
import numpy as np
import pandas as pd

class DecoderTrainerAndTester:
    def __init__(self, occupancy_generator, decoder, gmmloss, learning_rate = 0.003, num_epochs = 5):
        """
        Initialize the PseudoDecoder with a reference to the occupancy generator.
        """
        self.occu_gen = occupancy_generator
        self.decoder = decoder
        self.gmmloss = gmmloss
        self.lr = learning_rate
        self.num_epochs = num_epochs

    def train_model(self, train_loader, val_loader, occupancy_bins):
        """
        Mimic one epoch of training by processing all batches from the dataloader.
        """
        optimizer = optim.Adam(self.decoder.parameters(), lr = self.lr)
        # scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, "min", factor = 0.5, verbose = True)
        torch.autograd.set_detect_anomaly(True)
        for epoch in range(self.num_epochs):
            print(f"Epoch {epoch+1}/{self.num_epochs}")
            total_loss = []
    
            for batch in train_loader:
                gt_energy, gt_occuenergy, gt_hvacenergy, gt_occupancy_windows, hours, hours_norm, day_types, weather_temp, weather_sol, base_mu, prior_sigma, dates = batch # 后面那些之后再用！！
                with torch.no_grad():
                    aug_feature_list = [weather_temp, weather_sol, hours_norm, day_types] # diff. the input feature for all sample evaluation and that for loss propoation
                    optimal_occu_window = self.occu_gen.get_opt_samples_and_update_scores(
                        self.decoder, self.gmmloss, gt_energy, gt_occupancy_windows, hours, aug_feature_list, base_mu, prior_sigma
                    )
    
                # Calculate loss for all the occupancy samples in current batch
                other_feature_list = [weather_temp, weather_sol, hours_norm, day_types] # diff. the input feature for all sample evaluation and that for loss propoation
                occu_mu, occu_sigma, heating_cooling_mu, res_mu, res_sigma, occu_probs = self.decoder(optimal_occu_window, other_feature_list) 
                loss = self.gmmloss.compute_loss(optimal_occu_window, occu_mu, occu_sigma, base_mu, heating_cooling_mu, res_mu, res_sigma, gt_energy, prior_sigma)
                
                total_loss.append(loss.view(-1))
                #print(loss.mean().item())

                optimizer.zero_grad(set_to_none = True)
                loss.backward()
                optimizer.step()
    
            total_loss = torch.cat(total_loss)
            print(f"Epoch loss: {total_loss.mean().item()}")  # Just for monitoring during development
    
            # Update the temperature distribution at the end of each epoch
            self.occu_gen.update_temperature_distribution()
            # Update samples for only weekdays    
            self.occu_gen.update_samples()
            
            self.test_model(val_loader, occupancy_bins)

        print("Train completed.\n")
        

    def test_model(self, dataloader, occupancy_bins):
        """
        Validate the model performance over an entire validation dataset without updating model parameters.
        """
        total_occu_loss = []
        total_energy_loss = []
        
        all_gt_occu_ratios = []
        all_gt_energy = []
        all_gt_hvacenergy = []
        all_gt_occuenergy = []
        
        all_predicted_levels = []
        all_predicted_ratios = []
        all_predicted_ranges = []
        
        all_predicted_energy = []
        all_predicted_occuenergy = []
        all_predicted_hvacenergy = []
        all_predicted_resenergy = []
        
        all_dates = []

        with torch.no_grad():
            for batch in dataloader:
                gt_energy, gt_occuenergy, gt_hvacenergy, gt_occu_ratio, hours, hours_norm, day_types, weather_temp, weather_sol, base_mu, prior_sigma, dates = batch # 后面那些之后再用！！
                aug_feature_list = [weather_temp, weather_sol, hours_norm, day_types]
                optimal_occu_window = self.occu_gen.get_opt_samples_and_update_scores(
                    self.decoder, self.gmmloss, gt_energy, gt_occu_ratio, hours, aug_feature_list, base_mu, prior_sigma
                )

                # Calculate loss for all the occupancy samples in current batch
                other_feature_list = [weather_temp, weather_sol, hours_norm, day_types] # diff. the input feature for all sample evaluation and that for loss propoation
                occu_mu, occu_sigma, heating_cooling_mu, res_mu, res_sigma, occu_probs = self.decoder(optimal_occu_window, other_feature_list)
                occu_mu = occu_mu * occu_probs
                occu_sigma = occu_sigma * occu_probs
                heating_cooling_mu = heating_cooling_mu * occu_probs

                occu_mean, occu_range, occu_mse = self.compute_occupancy(occu_probs, gt_occu_ratio, occupancy_bins)
                #energy_mse = F.mse_loss((occu_mu.sum(dim=-1)+heating_cooling_mu+res_mu+base_mu), gt_energy)
                energy_mse = F.mse_loss(((occu_mu.sum(dim=-1)).view(-1)+(heating_cooling_mu.sum(dim=-1)).view(-1)+base_mu), gt_energy)
                total_occu_loss.append(occu_mse.view(-1))  # Append batch losses without reduction
                total_energy_loss.append(energy_mse.view(-1))
    
                # Save batch-wise ground truth and predictions
                all_gt_occu_ratios.append(gt_occu_ratio.view(-1))
                all_gt_energy.append(gt_energy.view(-1))
                all_gt_hvacenergy.append(gt_hvacenergy.view(-1))
                all_gt_occuenergy.append(gt_occuenergy.view(-1))
                
                all_predicted_levels.append(occu_probs.view(-1, optimal_occu_window.size(2)))
                #all_predicted_energy.append((occu_mu.sum(dim=-1)+heating_cooling_mu+res_mu+base_mu).view(-1))
                #all_predicted_energy.append((occu_mu.sum(dim=-1)+heating_cooling_mu+base_mu).view(-1))
                all_predicted_energy.append(((occu_mu.sum(dim=-1)).view(-1)+(heating_cooling_mu.sum(dim=-1)).view(-1)+base_mu))
                
                all_predicted_occuenergy.append((occu_mu.sum(dim=-1)+base_mu).view(-1))
                all_predicted_hvacenergy.append((heating_cooling_mu.sum(dim=-1)-self.gmmloss.offset).view(-1))
                all_predicted_resenergy.append(res_mu.view(-1))
                
                # Convert predictions to continuous values
                all_predicted_ratios.append(occu_mean.view(-1))
                all_predicted_ranges.append(occu_range.view(-1, 2)) # for the range, the dim is always 2
                # Update dates
                all_dates.extend(dates)
    
            # Concatenate along the time and batch dimensions
            all_gt_occu_ratios = torch.cat(all_gt_occu_ratios)
            all_gt_energy = torch.cat(all_gt_energy)
            all_gt_occuenergy = torch.cat(all_gt_occuenergy)
            all_gt_hvacenergy = torch.cat(all_gt_hvacenergy)
            
            all_predicted_levels = torch.cat(all_predicted_levels, dim=0)  # Ensure dimensions are correct
            all_predicted_energy = torch.cat(all_predicted_energy, dim=0)
            all_predicted_occuenergy = torch.cat(all_predicted_occuenergy, dim=0)
            all_predicted_hvacenergy = torch.cat(all_predicted_hvacenergy, dim=0)
            all_predicted_resenergy = torch.cat(all_predicted_resenergy, dim=0)
            
            
            all_predicted_ratios = torch.cat(all_predicted_ratios)
            all_predicted_ranges = torch.cat(all_predicted_ranges, dim=0) # Ensure dimensions are correct
    
            total_occu_loss = torch.cat(total_occu_loss)
            total_energy_loss = torch.cat(total_energy_loss)
    
            all_dates = [date[0] for date in all_dates]
    
            #print(all_dates)
    
            # Placeholder for additional statistical evaluation and plotting
            # You can add metrics like accuracy per day, per 'Weekday'/'NonWorking', hourly accuracy, etc.
    
            print(f"Validation Loss (occupancy): {total_occu_loss.mean().item()}, Validation Loss (energy): {total_energy_loss.mean().item()}")
        return all_gt_occu_ratios.cpu().numpy(), all_gt_energy.cpu().numpy(),all_gt_occuenergy.cpu().numpy(), all_gt_hvacenergy.cpu().numpy(), all_predicted_energy.cpu().numpy(),all_predicted_occuenergy.cpu().numpy(),all_predicted_hvacenergy.cpu().numpy(),all_predicted_resenergy.cpu().numpy(),  all_predicted_levels.cpu().numpy(), all_predicted_ratios.cpu().numpy(), all_predicted_ranges.cpu().numpy(), total_occu_loss.cpu().numpy(), total_energy_loss.cpu().numpy(), pd.to_datetime(all_dates)  # Return mean loss or other statistics as necessary

    def compute_occupancy(self, occupancy_probs, ground_truth, occupancy_bins, upper_lower = torch.tensor([0.25, 0.5, 0.75])):
        """
        Compute the mean, quantiles, and MSE loss of occupancy rates.
        
        Args:
        occupancy_probs (torch.Tensor): Probabilities for each Gaussian component [batch_size, num_steps, num_levels]
        ground_truth (torch.Tensor): Ground-truth continuous occupancy rates [batch_size, num_steps, 1]
        
        Returns:
        Tuple of (mean, lower_quantile, upper_quantile, mse_loss)
        """
        # Ensure input is float for subsequent calculations
        means = self.decoder.plugloads_vector
        #print(means)
        sigmas = self.decoder.define_occu_sigma_vector(occupancy_bins)

        # Mean calculation: sum(weights * means)
        #means =  means.unsqueeze(0).unsqueeze(0)
        #means = means.expand(-1, occupancy_probs.size(1), -1)
        #print(means*occupancy_probs)
        #expected_means = (means*occupancy_probs).sum(dim=2)

        # Quantile calculation (approximate using the CDF of the normal distribution)
        std_normal = torch.distributions.Normal(0, 1)
        lower_quantile = torch.sum(occupancy_probs * (means + std_normal.icdf(upper_lower[0]) * sigmas), dim=-1, keepdim=True)
        expected_means = torch.sum(occupancy_probs * (means + std_normal.icdf(upper_lower[1]) * sigmas), dim=-1, keepdim=True)
        upper_quantile = torch.sum(occupancy_probs * (means + std_normal.icdf(upper_lower[2]) * sigmas), dim=-1, keepdim=True)

        #print(expected_means)

        # Combine quantiles into one tensor with last dimension as 2
        quantiles = torch.cat((lower_quantile, upper_quantile), dim=-1)  # [batch_size, num_steps, 2]

        # MSE Loss calculation
        mse_loss = F.mse_loss(expected_means, ground_truth)

        return expected_means, quantiles, mse_loss

    # Placeholder for additional testing functions to be added later