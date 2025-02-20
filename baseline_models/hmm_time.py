import numpy as np
from pomegranate.distributions import Normal
from pomegranate.hmm import DenseHMM
import torch
from sklearn.preprocessing import StandardScaler

class TimeVaryingHMM:
    """
    Hidden Markov Model with time-dependent transitions for occupancy inference.
    Uses hour of day as a conditioning variable for transition probabilities.
    """
    def __init__(self, n_states=3):
        self.n_states = n_states
        self.hmm = None
        self.scaler = StandardScaler()
        self.cluster_rates = None
        
    def _create_time_varying_transitions(self, hour_indices):
        """
        Create time-varying transition matrices based on hour indices.
        Returns a tensor of shape (n_timesteps, n_states, n_states).
        """
        n_timesteps = len(hour_indices)
        transitions = torch.zeros((n_timesteps, self.n_states, self.n_states))
        
        for t in range(n_timesteps):
            hour = hour_indices[t]
            
            # Base transition probabilities
            if 0 <= hour < 6:  # Night (mostly staying in current state)
                diag_prob = 0.95
            elif 6 <= hour < 9:  # Morning transition
                diag_prob = 0.7
            elif 9 <= hour < 17:  # Working hours
                diag_prob = 0.85
            elif 17 <= hour < 20:  # Evening transition
                diag_prob = 0.7
            else:  # Late evening
                diag_prob = 0.9
                
            # Set diagonal (stay in same state)
            for i in range(self.n_states):
                transitions[t, i, i] = diag_prob
                
            # Distribute remaining probability to transitions
            off_diag_prob = (1 - diag_prob) / (self.n_states - 1)
            for i in range(self.n_states):
                for j in range(self.n_states):
                    if i != j:
                        transitions[t, i, j] = off_diag_prob
                        
        return transitions
    
    def _remove_weather_dependency(self, energy_data, temp_data):
        """
        Remove weather dependency from energy data using piecewise linear regression.
        """
        if temp_data is None:
            return energy_data
            
        # Fit piecewise linear model
        sorted_indices = np.argsort(temp_data)
        sorted_temp = temp_data[sorted_indices]
        sorted_energy = energy_data[sorted_indices]
        
        # Find breakpoint using simple variance reduction
        min_var = float('inf')
        best_break = None
        
        for i in range(len(sorted_temp)):
            if i < 10 or i > len(sorted_temp) - 10:
                continue
                
            left_energy = sorted_energy[:i]
            right_energy = sorted_energy[i:]
            
            total_var = np.var(left_energy) * len(left_energy) + np.var(right_energy) * len(right_energy)
            
            if total_var < min_var:
                min_var = total_var
                best_break = sorted_temp[i]
        
        # Fit two linear regressions
        mask_cold = temp_data <= best_break
        mask_hot = temp_data > best_break
        
        if np.sum(mask_cold) > 0:
            p_cold = np.polyfit(temp_data[mask_cold], energy_data[mask_cold], 1)
            cold_trend = np.polyval(p_cold, temp_data[mask_cold])
        else:
            cold_trend = np.zeros_like(energy_data[mask_cold])
            
        if np.sum(mask_hot) > 0:
            p_hot = np.polyfit(temp_data[mask_hot], energy_data[mask_hot], 1)
            hot_trend = np.polyval(p_hot, temp_data[mask_hot])
        else:
            hot_trend = np.zeros_like(energy_data[mask_hot])
            
        # Combine trends
        weather_trend = np.zeros_like(energy_data)
        weather_trend[mask_cold] = cold_trend
        weather_trend[mask_hot] = hot_trend
        
        # Remove trend
        detrended_energy = energy_data - weather_trend
        
        return detrended_energy
        
    def fit(self, energy_data, hour_indices, temp_data=None):
        """
        Fit the HMM model to the energy data.
        
        Parameters:
        -----------
        energy_data : array-like
            Energy consumption data
        hour_indices : array-like
            Hour of day (0-23) for each data point
        temp_data : array-like, optional
            Temperature data for weather dependency removal
        """
        # Remove weather dependency if temperature data is provided
        processed_energy = self._remove_weather_dependency(energy_data, temp_data)
        
        # Ensure 2D array for StandardScaler
        processed_energy_2d = processed_energy.reshape(-1, 1)
        
        # Scale the energy data
        scaled_energy = self.scaler.fit_transform(processed_energy_2d)
        
        # Calculate initial means using k-means for better initialization
        from sklearn.cluster import KMeans
        kmeans = KMeans(n_clusters=self.n_states, random_state=42)
        kmeans.fit(scaled_energy)
        initial_means = kmeans.cluster_centers_.flatten()
        
        # Calculate cluster-specific variances
        labels = kmeans.labels_
        initial_vars = []
        for i in range(self.n_states):
            cluster_data = scaled_energy[labels == i]
            if len(cluster_data) > 0:
                var = np.var(cluster_data)
                # Ensure minimum variance
                initial_vars.append(max(var, 0.1))
            else:
                initial_vars.append(1.0)
        
        # Sort means and variances
        sort_idx = np.argsort(initial_means)
        initial_means = initial_means[sort_idx]
        initial_vars = np.array(initial_vars)[sort_idx]
        
        # Initialize emission distributions with explicit parameters
        emissions = []
        for i in range(self.n_states):
            mean = torch.tensor([initial_means[i]], dtype=torch.float32)
            cov = torch.tensor([initial_vars[i]], dtype=torch.float32)
            
            dist = Normal(
                means=mean,
                covs=cov,
                covariance_type='diag',
                min_cov=0.1,  # Set a higher minimum covariance
                inertia=0.5   # Increase inertia to stabilize updates
            )
            emissions.append(dist)
        
        # Create time-varying transitions with more conservative probabilities
        transitions = self._create_time_varying_transitions(hour_indices)
        
        # Initialize the HMM with pre-initialized distributions
        self.hmm = DenseHMM(distributions=emissions)
        self.hmm.transitions = transitions
        
        # Prepare input tensor and ensure no NaN values
        X = torch.tensor(scaled_energy, dtype=torch.float32)
        X = X.reshape(1, -1, 1)
        
        if torch.isnan(X).any():
            raise ValueError("Input contains NaN values")
        
        # Fit the model with multiple attempts if needed
        max_attempts = 3
        base_min_cov = 0.1
        
        for attempt in range(max_attempts):
            try:
                self.hmm.fit(X)  # Remove max_iter parameter
                break
            except ValueError as e:
                if "Variances must be positive" in str(e) and attempt < max_attempts - 1:
                    print(f"Warning: Attempt {attempt + 1} failed. Trying with larger minimum variance.")
                    min_cov = base_min_cov * (10 ** (attempt + 1))
                    # Reinitialize distributions with larger minimum variance and higher inertia
                    emissions = []
                    for i in range(self.n_states):
                        dist = Normal(
                            means=torch.tensor([initial_means[i]], dtype=torch.float32),
                            covs=torch.tensor([max(initial_vars[i], min_cov)], dtype=torch.float32),
                            covariance_type='diag',
                            min_cov=min_cov,
                            inertia=0.7  # Increase inertia even more for stability
                        )
                        emissions.append(dist)
                    self.hmm = DenseHMM(distributions=emissions)
                    self.hmm.transitions = transitions
                else:
                    raise
        
        # Calculate cluster rates (occupancy levels)
        labels = self.predict(energy_data, hour_indices)
        unique_labels = np.unique(labels)
        self.cluster_rates = np.zeros(self.n_states)
        
        for label in unique_labels:
            mask = (labels == label)
            self.cluster_rates[label] = np.mean(processed_energy[mask])
        
        # Sort states by their mean energy consumption
        sort_idx = np.argsort(self.cluster_rates)
        self.cluster_rates = self.cluster_rates[sort_idx]
        
        # Update model parameters to maintain sorted order
        new_transitions = transitions[:, sort_idx][:, :, sort_idx]
        new_emissions = [self.hmm.distributions[i] for i in sort_idx]
        
        # Re-initialize HMM with sorted parameters
        self.hmm = DenseHMM(distributions=new_emissions)
        self.hmm.transitions = new_transitions
        
    def predict(self, energy_data, hour_indices, temp_data=None):
        """
        Predict the occupancy states for the given energy data.
        
        Parameters:
        -----------
        energy_data : array-like
            Energy consumption data
        hour_indices : array-like
            Hour of day (0-23) for each data point
        temp_data : array-like, optional
            Temperature data for weather dependency removal
            
        Returns:
        --------
        array-like
            Predicted occupancy states
        """
        # Remove weather dependency if temperature data is provided
        processed_energy = self._remove_weather_dependency(energy_data, temp_data)
        
        # Ensure 2D array for StandardScaler
        processed_energy_2d = processed_energy.reshape(-1, 1)
        
        # Scale the energy data
        scaled_energy = self.scaler.transform(processed_energy_2d)  # This will maintain 2D shape
        
        # Create time-varying transitions
        transitions = self._create_time_varying_transitions(hour_indices)
        
        # Set transitions and predict states
        self.hmm.transitions = transitions
        
        # Convert to tensor and ensure exactly 3 dimensions (batch, sequence_length, features)
        X = torch.tensor(scaled_energy, dtype=torch.float32)
        if X.dim() == 1:
            # Reshape to (1, sequence_length, 1)
            X = X.view(1, -1, 1)
        elif X.dim() == 2:
            # Add batch dimension
            X = X.unsqueeze(0)
            
        predictions = self.hmm.predict(X=X)
        return predictions.squeeze(0)  # Remove batch dimension
        
    def predict_proba(self, energy_data, hour_indices, temp_data=None):
        """
        Predict the probability of each occupancy state for the given energy data.
        
        Parameters:
        -----------
        energy_data : array-like
            Energy consumption data
        hour_indices : array-like
            Hour of day (0-23) for each data point
        temp_data : array-like, optional
            Temperature data for weather dependency removal
            
        Returns:
        --------
        array-like
            Probability of each state for each time point
        """
        # Remove weather dependency if temperature data is provided
        processed_energy = self._remove_weather_dependency(energy_data, temp_data)
        
        # Ensure 2D array for StandardScaler
        processed_energy_2d = processed_energy.reshape(-1, 1)
        
        # Scale the energy data
        scaled_energy = self.scaler.transform(processed_energy_2d)  # This will maintain 2D shape
        
        # Create time-varying transitions
        transitions = self._create_time_varying_transitions(hour_indices)
        
        # Set transitions and predict probabilities
        self.hmm.transitions = transitions
        
        # Convert to tensor and ensure exactly 3 dimensions (batch, sequence_length, features)
        X = torch.tensor(scaled_energy, dtype=torch.float32)
        if X.dim() == 1:
            # Reshape to (1, sequence_length, 1)
            X = X.view(1, -1, 1)
        elif X.dim() == 2:
            # Add batch dimension
            X = X.unsqueeze(0)
            
        probabilities = self.hmm.predict_proba(X=X)
        return probabilities.squeeze(0)  # Remove batch dimension
        
    def plot_diagnostics(self, energy_data, hour_indices, temp_data=None):
        """
        Plot diagnostic information about the model.
        
        Parameters:
        -----------
        energy_data : array-like
            Energy consumption data
        hour_indices : array-like
            Hour of day (0-23) for each data point
        temp_data : array-like, optional
            Temperature data for weather dependency removal
        """
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        # Get predictions and probabilities
        predictions = self.predict(energy_data, hour_indices, temp_data)
        probabilities = self.predict_proba(energy_data, hour_indices, temp_data)
        
        # Convert predictions to numpy if they're torch tensors
        if isinstance(predictions, torch.Tensor):
            predictions = predictions.cpu().numpy()
        if isinstance(probabilities, torch.Tensor):
            probabilities = probabilities.cpu().numpy()
            
        # Create figure with subplots
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10))
        
        # Plot 1: Energy data with cluster assignments
        for i in range(self.n_states):
            mask = (predictions == i)
            ax1.scatter(np.arange(len(energy_data))[mask], 
                       energy_data[mask], 
                       label=f'State {i}',
                       alpha=0.5)
        
        ax1.set_xlabel('Time')
        ax1.set_ylabel('Energy Consumption')
        ax1.set_title('Energy Consumption with State Assignments')
        ax1.legend()
        
        # Plot 2: State probabilities over time
        for i in range(self.n_states):
            ax2.plot(probabilities[:, i], label=f'State {i}')
        
        ax2.set_xlabel('Time')
        ax2.set_ylabel('State Probability')
        ax2.set_title('State Probabilities Over Time')
        ax2.legend()
        
        plt.tight_layout()
        plt.show()
        
        # Print state information
        print("\nState Information:")
        for i in range(self.n_states):
            mask = (predictions == i)
            print(f"\nState {i}:")
            print(f"  Mean Energy: {np.mean(energy_data[mask.astype(bool)]):.2f}")
            print(f"  Population: {np.sum(mask.astype(bool))}")
            print(f"  Normalized Rate: {self.cluster_rates[i]:.2f}")
