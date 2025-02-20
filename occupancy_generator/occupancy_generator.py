import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import os

class StochasticOccupancyGenerator:
    def __init__(self, reference_schedule_path, occupancy_levels=None, peaking_hours=(6, 20), num_samples=None, num_steps = 24, sequence_length=6):
        self.device = (
                        torch.device("cuda") if torch.cuda.is_available()
                        #else torch.device("mps") if torch.backends.mps.is_available()
                        else torch.device("cpu")
                      )
        if occupancy_levels is None:
            occupancy_levels = [0, 1/3, 2/3, 1]  # Default occupancy ratios
        self.occupancy_levels = np.array(occupancy_levels)
        self.reference_schedule = pd.read_csv(reference_schedule_path)
        self.peaking_hours = peaking_hours
        self.num_steps = num_steps # Assume we have hourly steps (can also be 15-min levels, i.e. 96 steps)
        self.sequence_length= sequence_length
        
        if num_samples is None:
            num_samples = {
                'Weekdays': 1000,
                'Saturday': 500,
                'Sunday': 500  # Default sample sizes
            }  # Default occupancy ratios
        self.num_samples = num_samples
        self.logit_matrices = {
            'Weekdays': None,
            'Saturday': None,
            'Sunday': None
        }
        self.temperature_profiles = {}
        self.generate_logit_matrices()
        self.initialize_temperature_profiles()

        self.data_store = {'occupancy': None, 'temperature': None, 'scores': None}
        self.initialize_data_storage()
        
    def generate_logit_matrices(self):
        # Generate logit matrices for each day type
        for column in ['Weekdays', 'Saturday', 'Sunday']:
            self.logit_matrices[column] = self.generate_single_logit_matrix(self.reference_schedule[column])

    def generate_single_logit_matrix(self, reference_column):
        # Generate a logit matrix for a single column of the reference schedule
        logit_matrix = []
        for value in reference_column:
            # Calculate the closest levels
            distances = np.abs(self.occupancy_levels - value)
            sorted_indices = np.argsort(distances)  # Get indices of sorted distances
            logit_row = np.zeros(4, dtype=int)
            # Assign values from 3 to 0 (most likely to least likely)
            for rank, index in enumerate(sorted_indices):
                if value in range(self.peaking_hours[0], self.peaking_hours[1]):
                    logit_row[index] = 3 - 0.5 * rank
                else:
                    logit_row[index] = 3 - 3*rank
            logit_matrix.append(logit_row)
        return torch.tensor(np.array(logit_matrix)).to(self.device)

    def initialize_temperature_profiles(self):

        # Define mean and variance for peak and off-peak hours
        peak_mean, peak_variance = 10, 15
        off_peak_mean, off_peak_variance = 0.0001, 0.00001
        med_mean, med_variance = 0.02, 0.01
        # Create temperature profiles for each day type
        for day_type in ['Weekdays', 'Saturday', 'Sunday']:
            if day_type == 'Weekdays':
                mean_vector = np.array([peak_mean if self.peaking_hours[0] <= hour < self.peaking_hours[1] else off_peak_mean for hour in range(24)])
                variance_vector = np.array([peak_variance if self.peaking_hours[0] <= hour < self.peaking_hours[1] else off_peak_variance for hour in range(24)])

                
            elif day_type == 'Saturday':
                mean_vector = np.array([med_mean if self.peaking_hours[0] <= hour < self.peaking_hours[1] else off_peak_mean for hour in range(24)])
                variance_vector = np.array([med_variance if self.peaking_hours[0] <= hour < self.peaking_hours[1] else off_peak_variance for hour in range(24)])

                
            else:
                mean_vector = np.array([off_peak_mean for hour in range(self.num_steps)])
                variance_vector = np.array([off_peak_variance for hour in range(self.num_steps)])
                
            self.temperature_profiles[day_type] = (torch.tensor(mean_vector, dtype=torch.float32).to(self.device), torch.diag(torch.tensor(variance_vector, dtype=torch.float32)).to(self.device))

    def sample_temperature(self, day_type):
        mean_vector, cov_matrix = self.temperature_profiles[day_type]
        
        # Only move to CPU if using MPS backend
        if self.device.type == 'mps':
            mean_vector_cpu = mean_vector.cpu()
            cov_matrix_cpu = cov_matrix.cpu()
            distribution = torch.distributions.MultivariateNormal(mean_vector_cpu, cov_matrix_cpu)
            temperatures = distribution.sample((self.num_samples[day_type], self.occupancy_levels.shape[0]))
            temperatures = temperatures.to(self.device)  # Move back to MPS
        else:
            # Keep on GPU (or CPU) for other device types
            distribution = torch.distributions.MultivariateNormal(mean_vector, cov_matrix)
            temperatures = distribution.sample((self.num_samples[day_type], self.occupancy_levels.shape[0]))
        
        temperatures = temperatures.transpose(0,2)
        temperatures = torch.clamp(temperatures, min=1e-5)
        return temperatures
    
    def generate_distribution_samples(self, day_type):
        #_x = np.exp(np.array(x) - np.max(np.array(x)/temperature))
        logit_matrix = torch.tensor(self.logit_matrices[day_type], dtype=torch.float32).unsqueeze(2).to(self.device)
        temperature_samples = self.sample_temperature(day_type)
        adjusted_logits = logit_matrix / temperature_samples
        probabilities = nn.functional.softmax(adjusted_logits, dim=1) # shape[steps, levels, samples]
        return probabilities, temperature_samples
    
    # From now, we implement the occupancy schedule optimization and Adaptive Importance Sampling based on Cross-Entropy method (AIS via CES)
    def initialize_data_storage(self):
        """ Initialize or reset data storage for occupancy and temperature samples and scores. """
        #num_levels = len(self.occupancy_levels)
        # Assume 'num_samples' is predefined or passed as an argument

        # Generate samples for Saturday and Sunday
        occupancy_sat, temperature_samples_sat = self.generate_distribution_samples("Saturday")
        occupancy_sun, temperature_samples_sun = self.generate_distribution_samples("Sunday")

        # Concatenate along the third dimension (sample dimension)
        occupancy_combined = torch.cat((occupancy_sat, occupancy_sun), dim=2)
        temperature_combined = torch.cat((temperature_samples_sat, temperature_samples_sun), dim=2)
        
        # Handle the "Weekday" case similarly to previous examples, generating and storing data
        occupancy, temperature_samples = self.generate_distribution_samples("Weekdays")

        self.data_store['occupancy'] = torch.stack((occupancy_combined, occupancy), dim=0) # the first dimension differentiate 'NonWorking' (0) and 'WorkingDays' (1)
        self.data_store['temperature']= torch.stack((temperature_combined, temperature_samples), dim=0)
        self.data_store['scores'] = torch.zeros((2, self.num_steps, self.num_samples['Weekdays']), dtype=torch.float32, device=self.device)


    def all_sample_evaluation(self, decoder, gmmloss, gt_energy, gt_occupancy_windows, rolledout_occupancy_windows, aug_feature_list, base_mu, prior_sigma, lambda_factor):
        """
        Prepare and replicate inputs for neural network processing. Many Replication is required to match the dimension of the occupancy samples as well as input tensors
    
        Args:
            decoder (torch.nn): the network that will be used for evaluation
            occupancy_windows(tensor): time window slices of occupancy samples according to hour range of this batch # Shape: [num_steps, num_levels, num_samples]

            batch_size (int): Number of replicates for the batch.
            other_feature_list (a list of torch.Tensors): A list of additional input features of size [batch_size, num_steps, feature_dims].
            
            lambda_factor: temperature-like scaling on softmax via lambda
    
        Returns:
            torch.Tensor: Occupancy tensor of size [batch_size, num_steps, num_samples].
            torch.Tensor: Replicated additional features tensor of size [batch_size, feature_dims, num_samples].
        """
        # Prepare inputs by replicating occupancy samples and any additional features needed
        # Replicate occupancy samples to match the batch size
        #occupancy_batch = rolledout_occupancy_windows.unsqueeze(0).repeat(batch_size, 1, 1, 1)  # Shape: [batch_size, num_steps, num_levels, num_samples]
        occupancy_batch = rolledout_occupancy_windows # already in this shape!!!!
        #occupancy_batch = occupancy_batch.permute(0, 1, 3, 2)  # Adjust shape to [batch_size, num_steps, num_samples, num_levels] if needed

        for i in range(len(aug_feature_list)):
            # Replicate additional features across the new samples dimension
            feature =  aug_feature_list[i].unsqueeze(-1)
            aug_feature_list[i] = feature.unsqueeze(3).repeat(1, 1, 1, occupancy_batch.shape[3])  # Replicate across num_samples (last dim.)
            #print(other_feature_list[i].shape)
    
        # Calculate loss for all the occupancy samples in current batch
        occu_mu, occu_sigma, heating_cooling_mu, res_mu, res_sigma, _ = decoder(occupancy_batch, aug_feature_list) ## Changed to the correct forward function
        step_loss = gmmloss.compute_loss(occupancy_batch, occu_mu, occu_sigma, base_mu, heating_cooling_mu, res_mu, res_sigma, gt_energy, prior_sigma)

        # Convert losses to logits and apply temperature-like scaling via lambda
        logit_scores = -lambda_factor * step_loss  # Apply lambda factor to modulate softmax
        weights = nn.functional.softmax(logit_scores, dim=2)  # Apply softmax along the num_samples dimension

        # Since weights do not have a num_levels dimension, they are applied equally across all levels
        # To apply weights, we need to align weights dimensions with occupancy_batch by adding a singleton dimension for num_levels
        weights = weights.unsqueeze(2)  # Now weights are [batch_size, num_steps, 1, num_samples]

        # Calculate the weighted average of occupancy across all samples
        # Result should be [batch_size, num_steps, num_levels]
        #optimal_input = torch.sum(weights * occupancy_batch, dim=3)  # Sum over num_samples dimension
        
        #Alternatively 还是用Argmax吧！！！
        # # Find the index of the maximum weight for each batch and step
        max_indices = torch.argmax(weights, dim=3)  # This gives you the index of the highest weight along the num_samples dimension
        # 
        # # Use these indices to select the corresponding optimal samples
        # # You need to expand max_indices to be used for indexing all levels in occupancy_batch

        max_indices_expanded = max_indices.unsqueeze(-1).expand(-1, -1, occupancy_batch.size(2), -1)

        # # Select the optimal samples using gathered indices
        optimal_input = torch.gather(occupancy_batch, 3, max_indices_expanded).squeeze(3)
        #print(optimal_input.shape)
    
        return optimal_input, weights

    def get_opt_samples_and_update_scores(self, decoder, gmmloss, gt_energy, gt_occupancy_windows, hours, other_feature_list, base_mu, prior_sigma, lambda_factor=1):
        """
        Update scores based on neural network feedback and calculate optimal sample combination
        handling day-type crossings and continuous two-day samples.
        """
        # Step 1: Detect day-type crossing in the batch
        batch_size = gt_energy.shape[0]
        day_types = other_feature_list[-1] #always as the last one
        
        unique_day_types = day_types[:, [0, -1]]
        #print(unique_day_types)
        #print(unique_day_types.shape)
        day_type_crossing = unique_day_types[:, 0] != unique_day_types[:, 1]
    
        # Step 2: Augment hours for day-type crossing
        hours_aug = hours.clone()
        crossing_mask = (hours < self.sequence_length) & day_type_crossing.unsqueeze(1)
        hours_aug[crossing_mask] += self.num_steps
        #print(hours_aug.shape)
    
        # Step 3: Construct two-day candidate samples
        #print(self.data_store['occupancy'])
        #print(self.data_store['occupancy'].shape)
        occupancy_two_days = torch.cat([
            self.data_store['occupancy'][unique_day_types[:, 0]],
            self.data_store['occupancy'][unique_day_types[:, 1]]
        ], dim=1)  # Concatenate along the step dimension

        step_scores = torch.zeros(batch_size, 2 * self.num_steps, self.num_samples['Weekdays'], device=self.device)
        occupancy_windows = torch.zeros(batch_size, self.sequence_length, len(self.occupancy_levels), self.num_samples['Weekdays'], device=self.device)
    
        # Step 4: Use "hours_aug" to slice proper "occupancy_windows" and compute optimal samples and weights
        for i in range (batch_size):
            occupancy_windows[i, :] = occupancy_two_days[i, hours_aug[i,:].cpu().tolist()]
        #print(occupancy_windows.shape)
        optimal_input, weights = self.all_sample_evaluation(decoder, gmmloss, gt_energy, gt_occupancy_windows, occupancy_windows, other_feature_list, base_mu, prior_sigma, lambda_factor=lambda_factor)
        for i in range (batch_size):
            step_scores[i, hours_aug[i,:].cpu().tolist(), :] = weights[i, :, 0, :]
    
        # Step 5: Rearrange step_scores and aggregate scores
        rearranged_scores = torch.zeros(2, batch_size, self.num_steps, self.num_samples['Weekdays'], device=self.device)
        for i in range(batch_size):
            if unique_day_types[i, 0] == 0:  # Assuming 0 is Non-working
                rearranged_scores[0, i, :] = step_scores[i, :self.num_steps]
            else:
                rearranged_scores[1, i, :] = step_scores[i, :self.num_steps]
    
            if unique_day_types[i, 1] == 0:
                rearranged_scores[0, i, :] = step_scores[i, self.num_steps:]
            else:
                rearranged_scores[1, i, :] = step_scores[i, self.num_steps:]
    
        # Sum over all batches to reduce the batch dimension
        final_scores = rearranged_scores.sum(dim=1)
    
        # Step 6: Apply weights to update scores, considering peaking hours for weekdays
        for dt in [0,1]:
            if dt == 1:
                peaking_mask = (torch.arange(self.num_steps) >= self.peaking_hours[0]) & (torch.arange(self.num_steps) < self.peaking_hours[1])
                final_scores[dt, :, :] *= peaking_mask.unsqueeze(1).to(self.device)  # Apply mask
            self.data_store['scores'][dt,:,:] += final_scores[dt, :, :]
    
        return optimal_input

    def update_temperature_distribution(self, day_type_gen='Weekdays', day_type=1):
        """ Update the temperature distribution using the Cross-Entropy method. """
        # Use accumulated scores to update distribution
        weights = torch.nn.functional.softmax(self.data_store['scores'][day_type], dim=1) # using only weekdays, shape [num_steps, num_samples]
        
        # Assuming temperature shape: [num_steps, num_levels, num_samples]
        temperature = self.data_store['temperature'][day_type]
        # Aggregate temperature across levels from the beginning
        aggregated_temperature = temperature.mean(dim=1)  # shape: [num_steps, num_samples], average over num_levels
        weighted_agg_temp = aggregated_temperature * weights

        # Calculate the weighted mean across all samples
        mean = torch.sum(weighted_agg_temp, dim=1)  # shape: [24], weighted sum over num_samples

        # Updating covariance only for peak hours
        start_peak, end_peak = self.peaking_hours
        temp_peak = weighted_agg_temp[start_peak:end_peak, :]  # shape: [num_peaking_hours, num_samples]
    
        # Compute the covariance matrix for the peak hours, actually this only apply to the "Weekday" case. For now we also only update this case!!!
        #covariance_peak = torch.cov(temp_peak)
        # covariance_peak = torch.zeros((end_peak - start_peak, end_peak - start_peak), device=temperature.device)
        # for i in range(end_peak - start_peak):
        #     for j in range(end_peak - start_peak):
        #         cov_ij = torch.cov(temp_peak[i, :], temp_peak[j, :], aweights=weights[start_peak:end_peak, :].mean(dim=1), correction=0)
        #         covariance_peak[i, j] = cov_ij
    
        # Update the covariance matrix in the temperature profiles
        full_covariance = self.temperature_profiles[day_type_gen][1]  # Assuming stored as diagonal
        #full_covariance[start_peak:end_peak, start_peak:end_peak] = covariance_peak

        self.temperature_profiles[day_type_gen] = (mean, full_covariance)
        self.data_store['scores'][day_type] = torch.zeros((self.num_steps, self.num_samples['Weekdays'])) # reset scores at the end of epoch
        

    def update_samples(self, day_type_gen='Weekdays', day_type_store = 1):
        """ Update data storage for occupancy and temperature samples. 现在只有工作日！！！！ """
        #num_levels = len(self.occupancy_levels)
        # Assume 'num_samples' is predefined or passed as an argument

        occupancy, temperature_samples = self.generate_distribution_samples(day_type_gen)
        self.data_store['occupancy'][day_type_store] = occupancy
        self.data_store['temperature'][day_type_store] = temperature_samples
        
""" 
Consider elite samples by changing here
def update_temperature_distribution(self, day_type, elite_fraction=0.2):

    scores = self.data_store[day_type]['scores']
    weights = torch.nn.functional.softmax(scores, dim=1)

    # Determine the cutoff for elite samples
    elite_threshold = torch.quantile(weights, 1 - elite_fraction, dim=1, keepdim=True)
    elite_mask = weights >= elite_threshold

    # Apply the mask to weights and temperatures
    elite_weights = weights * elite_mask
    elite_temperatures = self.data_store[day_type]['temperature'] * elite_mask.unsqueeze(1)

    # Normalize weights to sum to 1 after selecting elites
    elite_weights /= elite_weights.sum(dim=1, keepdim=True)

    # Proceed with mean and covariance updates using only elite samples
    # Similar to previous implementation but using elite_weights and elite_temperatures
    
"""