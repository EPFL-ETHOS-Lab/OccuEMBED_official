import numpy as np
import torch
from pomegranate.distributions._distribution import Distribution
from pomegranate.hmm import DenseHMM
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from scipy.stats import norm


class PiecewiseLinearEmission(Distribution):
    """
    Custom emission distribution with piecewise linear temperature dependency.
    """
    def __init__(self, n_breakpoints=1, inertia=0.0, frozen=False, check_data=True):
        super().__init__(inertia=inertia, frozen=frozen, check_data=check_data)
        self.n_breakpoints = n_breakpoints
        self.d = 2  # dimension of input: [energy, temperature]
        
        # Initialize parameters as torch Parameters for automatic optimization
        self.slopes = torch.nn.Parameter(torch.randn(n_breakpoints + 1))
        self.intercepts = torch.nn.Parameter(torch.randn(n_breakpoints + 1))
        self.breakpoints = torch.nn.Parameter(torch.zeros(n_breakpoints))
        self.log_var = torch.nn.Parameter(torch.zeros(1))  # log variance for numerical stability
        
        # Temperature for smooth transitions
        self.smooth_temp = 0.1
        
        # Initialize summary statistics
        self._reset_cache()
        
    def _reset_cache(self):
        """Reset the summary statistics."""
        self._w_sum = 0
        self._x_sum = torch.zeros(self.d)
        self._x2_sum = torch.zeros(self.d, self.d)
        
    def _initialize(self, d):
        """Initialize the distribution with dimension d."""
        self.d = d
        self._reset_cache()
        
    def sample(self, n):
        """Generate n samples from the distribution."""
        raise NotImplementedError("Sampling not implemented for PiecewiseLinearEmission")
        
    def summarize(self, X, sample_weight=None):
        """Update sufficient statistics for fitting the distribution."""
        if sample_weight is None:
            sample_weight = torch.ones(len(X))
            
        # Ensure correct dimensions
        sample_weight = sample_weight.view(-1, 1)  # Shape: (n_samples, 1)
            
        self._w_sum += torch.sum(sample_weight)
        self._x_sum += torch.sum(sample_weight * X, dim=0)  # Shape: (2,)
        
        # Compute outer product for covariance
        X_expanded = X.unsqueeze(2)  # Shape: (n_samples, 2, 1)
        X_outer = X_expanded @ X_expanded.transpose(1, 2)  # Shape: (n_samples, 2, 2)
        self._x2_sum += torch.sum(sample_weight.unsqueeze(-1) * X_outer, dim=0)  # Shape: (2, 2)
        
    def from_summaries(self):
        """Update parameters of the distribution from sufficient statistics."""
        if self._w_sum < 1e-7:
            return
            
        # Update means using summary statistics
        means = self._x_sum / self._w_sum
        
        # Initialize breakpoints based on temperature quantiles
        temp_mean = means[1].item()
        temp_std = torch.sqrt((self._x2_sum[1,1] / self._w_sum) - temp_mean**2).item()
        
        # Set breakpoints at mean ± std for better coverage
        if self.n_breakpoints == 1:
            self.breakpoints.data = torch.tensor([temp_mean])
        else:
            quantiles = torch.linspace(0.2, 0.8, self.n_breakpoints)
            self.breakpoints.data = torch.tensor([
                temp_mean + temp_std * norm.ppf(q.item()) for q in quantiles
            ])
        
        # Initialize slopes with some variation
        self.slopes.data = torch.randn(self.n_breakpoints + 1) * 0.1
        
        # Initialize intercepts to maintain continuity at breakpoints
        self.intercepts.data = torch.zeros(self.n_breakpoints + 1)
        for i in range(1, self.n_breakpoints + 1):
            prev_slope = self.slopes[i-1]
            curr_slope = self.slopes[i]
            breakpoint = self.breakpoints[i-1]
            self.intercepts.data[i] = (prev_slope - curr_slope) * breakpoint + self.intercepts[i-1]
        
        # Update variance
        centered = self._x2_sum / self._w_sum - torch.outer(means, means)
        self.log_var.data = torch.log(torch.diag(centered).mean().unsqueeze(0))
        
        # Reset cache
        self._reset_cache()
        
    def _compute_mean(self, temp):
        """Compute mean energy consumption based on temperature."""
        # Ensure temp is a tensor
        if not isinstance(temp, torch.Tensor):
            temp = torch.tensor(temp, dtype=torch.float32)
        
        # Reshape temp if needed
        if temp.dim() == 1:
            temp = temp.unsqueeze(-1)
        
        # Compute sigmoid weights for smooth transitions
        weights = torch.sigmoid((temp - self.breakpoints.unsqueeze(0)) / self.smooth_temp)
        means = torch.zeros_like(temp.squeeze())
        
        # First piece (temp <= first breakpoint)
        means += (1 - weights[:, 0]) * (self.slopes[0] * temp.squeeze() + self.intercepts[0])
        
        # Middle pieces (between breakpoints)
        for i in range(1, self.n_breakpoints):
            w = weights[:, i-1] - weights[:, i]
            means += w * (self.slopes[i] * temp.squeeze() + self.intercepts[i])
        
        # Last piece (temp > last breakpoint)
        means += weights[:, -1] * (self.slopes[-1] * temp.squeeze() + self.intercepts[-1])
        
        return means
        
    def log_probability(self, X):
        """
        Compute log probability of observations.
        X should be a tensor with shape (batch_size, 2) where X[:, 0] is energy and X[:, 1] is temperature.
        """
        energy, temp = X[:, 0], X[:, 1]
        means = self._compute_mean(temp)
        variance = torch.exp(self.log_var)
        
        return -0.5 * ((energy - means)**2 / variance + torch.log(2 * np.pi * variance))


class TimeVaryingHMMDirect:
    """
    Hidden Markov Model with time-dependent transitions and direct temperature dependency
    in emission probabilities for occupancy inference.
    """
    def __init__(self, n_states=3, n_breakpoints=1):
        self.n_states = n_states
        self.n_breakpoints = n_breakpoints
        self.hmm = None
        self.energy_scaler = StandardScaler()
        self.temp_scaler = StandardScaler()
        self.cluster_rates = None
        
    def _create_time_varying_transitions(self, hour_indices):
        """Create time-varying transition matrices based on hour indices."""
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
        
    def fit(self, energy_data, hour_indices, temp_data):
        """
        Fit the HMM model to the energy data.
        
        Parameters:
        -----------
        energy_data : array-like
            Energy consumption data
        hour_indices : array-like
            Hour of day (0-23) for each data point
        temp_data : array-like
            Temperature data
        """
        # Scale the data
        scaled_energy = self.energy_scaler.fit_transform(energy_data.reshape(-1, 1))
        scaled_temp = self.temp_scaler.fit_transform(temp_data.reshape(-1, 1))
        
        # Combine energy and temperature data
        X = torch.tensor(np.hstack([scaled_energy, scaled_temp]), dtype=torch.float32)
        if X.dim() == 2:
            X = X.unsqueeze(0)  # Add batch dimension
            
        # Initialize emission distributions
        emissions = [PiecewiseLinearEmission(n_breakpoints=self.n_breakpoints) 
                    for _ in range(self.n_states)]
        
        # Create time-varying transitions
        transitions = self._create_time_varying_transitions(hour_indices)
        
        # Initialize and fit the HMM
        self.hmm = DenseHMM(distributions=emissions)
        self.hmm.transitions = transitions
        self.hmm.fit(X=X)
        
        # Calculate cluster rates
        labels = self.predict(energy_data, hour_indices, temp_data)
        unique_labels = np.unique(labels)
        self.cluster_rates = np.zeros(self.n_states)
        
        for label in unique_labels:
            mask = (labels == label)
            self.cluster_rates[label] = np.mean(energy_data[mask])
            
        # Sort states by their mean energy consumption
        sort_idx = np.argsort(self.cluster_rates)
        self.cluster_rates = self.cluster_rates[sort_idx]
        
        # Update model parameters to maintain sorted order
        new_transitions = transitions[:, sort_idx][:, :, sort_idx]
        new_emissions = [self.hmm.distributions[i] for i in sort_idx]
        
        self.hmm = DenseHMM(distributions=new_emissions)
        self.hmm.transitions = new_transitions
        self.hmm.fit(X=X)
        
    def predict(self, energy_data, hour_indices, temp_data):
        """Predict the occupancy states."""
        # Scale the data
        scaled_energy = self.energy_scaler.transform(energy_data.reshape(-1, 1))
        scaled_temp = self.temp_scaler.transform(temp_data.reshape(-1, 1))
        
        # Combine energy and temperature data
        X = torch.tensor(np.hstack([scaled_energy, scaled_temp]), dtype=torch.float32)
        if X.dim() == 2:
            X = X.unsqueeze(0)
            
        # Create time-varying transitions
        transitions = self._create_time_varying_transitions(hour_indices)
        self.hmm.transitions = transitions
        
        predictions = self.hmm.predict(X=X)
        return predictions.squeeze(0)
        
    def predict_proba(self, energy_data, hour_indices, temp_data):
        """Predict probability of each state."""
        # Scale the data
        scaled_energy = self.energy_scaler.transform(energy_data.reshape(-1, 1))
        scaled_temp = self.temp_scaler.transform(temp_data.reshape(-1, 1))
        
        # Combine energy and temperature data
        X = torch.tensor(np.hstack([scaled_energy, scaled_temp]), dtype=torch.float32)
        if X.dim() == 2:
            X = X.unsqueeze(0)
            
        # Create time-varying transitions
        transitions = self._create_time_varying_transitions(hour_indices)
        self.hmm.transitions = transitions
        
        probabilities = self.hmm.predict_proba(X=X)
        return probabilities.squeeze(0)
        
    def plot_diagnostics(self, energy_data, hour_indices, temp_data):
        """Plot diagnostic information about the model."""
        # Get predictions and probabilities
        predictions = self.predict(energy_data, hour_indices, temp_data)
        probabilities = self.predict_proba(energy_data, hour_indices, temp_data)
        
        # Convert predictions to numpy if they're torch tensors
        if isinstance(predictions, torch.Tensor):
            predictions = predictions.detach().cpu().numpy()
        if isinstance(probabilities, torch.Tensor):
            probabilities = probabilities.detach().cpu().numpy()
            
        # Create figure with subplots
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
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
        
        # Plot 3: Temperature dependency for each state
        # Create a finer temperature grid for smooth plotting
        temp_min, temp_max = np.min(temp_data), np.max(temp_data)
        margin = 0.1 * (temp_max - temp_min)
        temp_grid = np.linspace(temp_min - margin, temp_max + margin, 200)
        scaled_temp_grid = self.temp_scaler.transform(temp_grid.reshape(-1, 1)).flatten()
        
        # Plot the piecewise linear relationships
        for i in range(self.n_states):
            emission = self.hmm.distributions[i]
            means = emission._compute_mean(torch.tensor(scaled_temp_grid, dtype=torch.float32))
            means = self.energy_scaler.inverse_transform(means.detach().numpy().reshape(-1, 1))
            ax3.plot(temp_grid, means, label=f'State {i}')
            
            # Plot breakpoints
            breakpoints = self.temp_scaler.inverse_transform(
                emission.breakpoints.detach().cpu().numpy().reshape(-1, 1)).flatten()
            for bp in breakpoints:
                ax3.axvline(bp, color='gray', linestyle='--', alpha=0.3)
            
        ax3.scatter(temp_data, energy_data, alpha=0.1, color='gray', label='Data')
        ax3.set_xlabel('Temperature')
        ax3.set_ylabel('Energy Consumption')
        ax3.set_title('Temperature Dependency by State')
        ax3.legend()
        
        # Plot 4: Distribution of energy consumption for each state
        for i in range(self.n_states):
            mask = (predictions == i)
            ax4.hist(energy_data[mask], bins=30, alpha=0.5, 
                    density=True, label=f'State {i}')
        ax4.set_xlabel('Energy Consumption')
        ax4.set_ylabel('Density')
        ax4.set_title('Energy Distribution by State')
        ax4.legend()
        
        plt.tight_layout()
        plt.show()
        
        # Print state information
        print("\nState Information:")
        for i in range(self.n_states):
            mask = (predictions == i)
            print(f"\nState {i}:")
            print(f"  Mean Energy: {np.mean(energy_data[mask]):.2f}")
            print(f"  Population: {np.sum(mask)}")
            print(f"  Normalized Rate: {self.cluster_rates[i]:.2f}")
            
            # Print temperature dependency parameters
            emission = self.hmm.distributions[i]
            print("  Temperature Breakpoints:", 
                  self.temp_scaler.inverse_transform(
                      emission.breakpoints.detach().cpu().numpy().reshape(-1, 1)).flatten())
            print("  Slopes:", emission.slopes.detach().cpu().numpy())
            print("  Intercepts:", emission.intercepts.detach().cpu().numpy())
            print("  Variance:", torch.exp(emission.log_var).detach().cpu().item())
