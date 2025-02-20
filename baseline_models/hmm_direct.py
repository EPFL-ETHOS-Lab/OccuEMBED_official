import numpy as np
from hmmlearn import hmm
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

class HMMOccupancyDirect:
    """
    A class for estimating occupancy levels using Hidden Markov Models.
    Directly incorporates temperature and time-of-day as features in emission probabilities.
    """
    def __init__(self, n_components=4, max_occupancy=None):
        self.n_components = n_components
        self.max_occupancy = max_occupancy
        self.is_fitted = False
        self.cluster_labels = [f'Level {i+1}' for i in range(n_components)]
        
        # Initialize HMM with Gaussian emissions
        self.hmm = hmm.GaussianHMM(
            n_components=n_components,
            covariance_type='full',  # Full covariance to capture feature interactions
            n_iter=100,
            random_state=42
        )
    
    def _get_time_features(self, timestamps):
        """
        Extract time-of-day features from timestamps.
        Returns hour of day (0-23) encoded as circular features.
        """
        if isinstance(timestamps[0], str):
            timestamps = [datetime.strptime(ts, '%Y-%m-%d %H:%M:%S') for ts in timestamps]
        
        hours = np.array([ts.hour for ts in timestamps])
        
        # Convert hours to circular features
        hour_sin = np.sin(2 * np.pi * hours / 24)
        hour_cos = np.cos(2 * np.pi * hours / 24)
        
        return np.column_stack([hour_sin, hour_cos])
    
    def fit(self, energy_data, timestamps, temp_data):
        """
        Fit the HMM model to the training data, directly incorporating
        temperature and time-of-day information in emission probabilities.
        
        Parameters:
        -----------
        energy_data : array-like
            Energy consumption data
        timestamps : array-like
            Timestamps corresponding to energy data
        temp_data : array-like
            Temperature data
        """
        energy = np.array(energy_data).reshape(-1, 1)
        temp = np.array(temp_data).reshape(-1, 1)
        
        # Get time features
        time_features = self._get_time_features(timestamps)
        
        # Combine all features: [energy, temperature, time_sin, time_cos]
        X = np.column_stack([energy, temp, time_features])
        
        # Store feature names for later use
        self.feature_names = ['Energy', 'Temperature', 'Hour_sin', 'Hour_cos']
        
        # Store scaling information
        self.X_min = energy.min()
        self.X_max = energy.max()
        self.temp_min = temp.min()
        self.temp_max = temp.max()
        
        # Fit HMM
        self.hmm.fit(X)
        
        # Sort states by emission means (first dimension - energy)
        order = np.argsort(self.hmm.means_[:, 0])
        
        # Reorder model parameters
        self.hmm.means_ = self.hmm.means_[order]
        self.hmm.covars_ = self.hmm.covars_[order]
        self.hmm.transmat_ = self.hmm.transmat_[order][:, order]
        self.hmm.startprob_ = self.hmm.startprob_[order]
        
        # Calculate cluster rates
        self.cluster_rates = [
            (mean[0] - self.X_min) / (self.X_max - self.X_min)
            for mean in self.hmm.means_
        ]
        
        self.is_fitted = True
        return self
    
    def predict(self, energy_data, timestamps, temp_data):
        """
        Predict most likely state sequence and state probabilities.
        
        Parameters:
        -----------
        energy_data : array-like
            Energy consumption data
        timestamps : array-like
            Timestamps corresponding to energy data
        temp_data : array-like
            Temperature data
        
        Returns:
        --------
        labels : array-like
            Most likely state sequence
        probabilities : array-like
            State probabilities for each time step
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        energy = np.array(energy_data).reshape(-1, 1)
        temp = np.array(temp_data).reshape(-1, 1)
        
        # Get time features
        time_features = self._get_time_features(timestamps)
        
        # Combine all features
        X = np.column_stack([energy, temp, time_features])
        
        # Get most likely state sequence
        labels = self.hmm.predict(X)
        
        # Get state probabilities
        probabilities = self.hmm.predict_proba(X)
        
        return labels, probabilities
    
    def plot_diagnostics(self, energy_data, timestamps, temp_data, is_training=True):
        """
        Plot diagnostic figures for model inspection.
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        energy = np.array(energy_data)
        temp = np.array(temp_data)
        
        # Create figure
        fig = plt.figure(figsize=(15, 12))
        
        # Get predictions
        labels, probs = self.predict(energy_data, timestamps, temp_data)
        
        # Plot 1: Energy distribution and state means
        plt.subplot(231)
        sns.histplot(data=energy, bins=50, stat='density', alpha=0.5)
        
        # Add vertical lines for state means (energy dimension)
        for i, mean in enumerate(self.hmm.means_):
            plt.axvline(x=mean[0], color=f'C{i}', linestyle='--',
                       label=f'State {i} Mean')
        
        plt.xlabel('Energy Consumption')
        plt.ylabel('Density')
        plt.legend()
        plt.title('Energy Distribution and State Means')
        
        # Plot 2: Temperature vs Energy colored by state
        plt.subplot(232)
        for i in range(self.n_components):
            mask = labels == i
            plt.scatter(temp[mask], energy[mask], 
                       label=f'State {i}', alpha=0.6)
            # Plot state means
            plt.scatter(self.hmm.means_[i, 1], self.hmm.means_[i, 0],
                       color=f'C{i}', marker='*', s=200, 
                       edgecolor='black', linewidth=1)
        plt.xlabel('Temperature')
        plt.ylabel('Energy Consumption')
        plt.legend()
        plt.title('Temperature vs Energy by State')
        
        # Plot 3: Time series of states
        plt.subplot(233)
        energy_flat = energy.flatten()
        x_indices = np.arange(len(energy_flat))
        for i in range(self.n_components):
            mask = labels == i
            plt.scatter(x_indices[mask], energy_flat[mask],
                       label=f'State {i}', alpha=0.6)
        plt.xlabel('Sample Index')
        plt.ylabel('Energy Consumption')
        plt.legend()
        plt.title('State Assignments')
        
        # Plot 4: Transition matrix
        plt.subplot(234)
        sns.heatmap(self.hmm.transmat_, annot=True, fmt='.2f', cmap='YlOrRd')
        plt.xlabel('To State')
        plt.ylabel('From State')
        plt.title('Transition Matrix')
        
        # Plot 5: Feature correlations within states
        plt.subplot(235)
        # Calculate average correlation matrix across states
        corr_matrices = []
        for i in range(self.n_components):
            cov = self.hmm.covars_[i]
            std = np.sqrt(np.diag(cov))
            corr = cov / np.outer(std, std)
            corr_matrices.append(corr)
        avg_corr = np.mean(corr_matrices, axis=0)
        
        sns.heatmap(avg_corr, annot=True, fmt='.2f', 
                   xticklabels=self.feature_names,
                   yticklabels=self.feature_names)
        plt.title('Average Feature Correlations')
        
        plt.tight_layout()
        plt.show()
        
        # Print state statistics
        print("\nState Statistics:")
        for i in range(self.n_components):
            mask = labels == i
            print(f"\nState {i}:")
            print(f"  Mean Energy: {self.hmm.means_[i, 0]:.2f}")
            print(f"  Mean Temperature: {self.hmm.means_[i, 1]:.2f}")
            print(f"  Population: {np.sum(mask)}")
            print(f"  Normalized Rate: {self.cluster_rates[i]:.2f}")
            print(f"  Initial Probability: {self.hmm.startprob_[i]:.2f}")
            
            # Print correlation between energy and temperature for this state
            cov = self.hmm.covars_[i]
            std = np.sqrt(np.diag(cov))
            corr = cov / np.outer(std, std)
            print(f"  Energy-Temperature Correlation: {corr[0, 1]:.2f}")
