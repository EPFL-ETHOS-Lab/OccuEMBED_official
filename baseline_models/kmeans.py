import numpy as np
from sklearn.cluster import KMeans as SKLearnKMeans
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
import seaborn as sns

class KMeansOccupancy:
    """
    A class for estimating occupancy levels using K-means clustering.
    Supports both hard clustering and soft assignments (based on distance), with weather dependency handling.
    """
    def __init__(self, n_components=4, max_occupancy=None):
        self.n_components = n_components
        self.max_occupancy = max_occupancy
        self.is_fitted = False
        self.cluster_labels = [f'Level {i+1}' for i in range(n_components)]
        
        self.kmeans = SKLearnKMeans(
            n_clusters=n_components,
            init='k-means++',
            n_init=10,
            max_iter=300,
            random_state=42
        )
    
    def _piecewise_linear_multi(self, x, *params):
        """
        Piecewise linear function with multiple breakpoints.
        """
        n_breaks = self.n_breaks
        breaks = params[:n_breaks]
        slopes = params[n_breaks:-1]
        base = params[-1]
        
        if n_breaks > 1:
            sorted_idx = np.argsort(breaks)
            breaks = np.array(breaks)[sorted_idx]
            slopes = np.array(slopes)[sorted_idx]
        
        result = np.full_like(x, base, dtype=float)
        
        prev_break = None
        for i, (break_point, slope) in enumerate(zip(breaks, slopes)):
            if prev_break is None:
                mask = x < break_point
                result[mask] += slope * (x[mask] - break_point)
            else:
                mask = (x >= prev_break) & (x < break_point)
                result[mask] += slope * (x[mask] - break_point)
            prev_break = break_point
        
        if len(breaks) > 0:
            mask = x >= breaks[-1]
            result[mask] += slopes[-1] * (x[mask] - breaks[-1])
        
        return result
    
    def _fit_weather_dependency(self, temp, energy, n_breaks=1):
        """
        Fit piecewise linear model to capture weather-dependent loads.
        """
        self.n_breaks = n_breaks
        
        # Sort temperature and energy data
        sort_idx = np.argsort(temp)
        temp_sorted = temp[sort_idx]
        energy_sorted = energy[sort_idx]
        
        # Calculate initial breakpoints and slopes
        percentiles = np.linspace(20, 80, n_breaks)
        initial_breaks = [np.percentile(temp, p) for p in percentiles]
        
        initial_slopes = []
        temp_segments = np.array_split(temp_sorted, n_breaks + 1)
        energy_segments = np.array_split(energy_sorted, n_breaks + 1)
        
        for t_seg, e_seg in zip(temp_segments, energy_segments):
            if len(t_seg) > 1:
                slope, _ = np.polyfit(t_seg, e_seg, 1)
                initial_slopes.append(slope)
            else:
                initial_slopes.append(0)
        
        initial_base = np.percentile(energy, 10)
        p0 = initial_breaks + initial_slopes + [initial_base]
        
        # Set bounds
        temp_min, temp_max = np.min(temp), np.max(temp)
        energy_min, energy_max = np.min(energy), np.max(energy)
        
        temp_margin = 0.1 * (temp_max - temp_min)
        breaks_bounds = [(temp_min + temp_margin, temp_max - temp_margin)] * n_breaks
        max_slope = 2 * (energy_max - energy_min) / (temp_max - temp_min)
        slopes_bounds = [(-max_slope, max_slope)] * (n_breaks + 1)
        base_bounds = [(energy_min, energy_max)]
        
        bounds = (
            [b[0] for b in breaks_bounds + slopes_bounds + base_bounds],
            [b[1] for b in breaks_bounds + slopes_bounds + base_bounds]
        )
        
        try:
            success = False
            for attempt in range(3):
                try:
                    self.weather_params, pcov = curve_fit(
                        self._piecewise_linear_multi,
                        temp,
                        energy,
                        p0=p0,
                        bounds=bounds,
                        maxfev=20000,
                        method='trf'
                    )
                    success = True
                    break
                except Exception as e:
                    if attempt < 2:
                        p0 = [p + np.random.normal(0, abs(p)*0.1) for p in p0]
                        continue
                    raise e
            
            if success:
                print("\nSuccessfully fitted weather dependency model")
                print(f"Number of breakpoints: {n_breaks}")
                print("\nBreakpoints (°C):")
                for i, bp in enumerate(sorted(self.weather_params[:n_breaks])):
                    print(f"  Breakpoint {i+1}: {bp:.2f}")
                print("\nSlopes (kW/°C):")
                for i, slope in enumerate(self.weather_params[n_breaks:-1]):
                    print(f"  Segment {i+1}: {slope:.2f}")
                print(f"\nBase load: {self.weather_params[-1]:.2f} kW")
                
        except Exception as e:
            print(f"Warning: Could not fit multi-segment model ({str(e)}). Using simple linear fit.")
            self.n_breaks = 1
            z = np.polyfit(temp, energy, 1)
            self.weather_params = [np.median(temp), z[0], z[0], z[1]]
    
    def _remove_weather_dependency(self, temp, energy):
        """
        Remove weather-dependent loads from total energy consumption.
        """
        if not hasattr(self, 'weather_params'):
            raise ValueError("Weather model not fitted. Call fit() with temperature data first.")
        
        weather_load = self._piecewise_linear_multi(temp, *self.weather_params)
        return energy - weather_load + np.median(weather_load)
    
    def _calculate_soft_assignments(self, X):
        """
        Calculate soft assignments based on distance to cluster centers.
        Uses a softmax-like function to convert distances to probabilities.
        """
        distances = np.zeros((X.shape[0], self.n_components))
        
        # Calculate distances to sorted centers
        for i in range(self.n_components):
            distances[:, i] = np.linalg.norm(X - self.kmeans.cluster_centers_[i], axis=1)
        
        # Convert distances to probabilities using softmax-like function
        distances = -distances  # Negative distances for softmax (closer = higher probability)
        exp_distances = np.exp(distances - np.max(distances, axis=1, keepdims=True))
        probabilities = exp_distances / np.sum(exp_distances, axis=1, keepdims=True)
        
        return probabilities
    
    def fit(self, energy_data, temp_data=None, n_breaks=1):
        """
        Fit the K-means model to the training data, optionally removing weather dependency first.
        """
        energy = np.array(energy_data)
        
        # Handle weather dependency if temperature data is provided
        if temp_data is not None:
            print("Fitting weather dependency model...")
            temp = np.array(temp_data)
            self._fit_weather_dependency(temp, energy, n_breaks)
            energy = self._remove_weather_dependency(temp, energy)
        
        # Reshape for KMeans
        energy = energy.reshape(-1, 1)
        
        # Fit KMeans
        self.kmeans.fit(energy)
        
        # Sort clusters by centers
        sort_idx = np.argsort(self.kmeans.cluster_centers_.flatten())
        
        # Update cluster centers and labels to maintain sorted order
        new_centers = self.kmeans.cluster_centers_[sort_idx]
        new_labels = np.zeros_like(self.kmeans.labels_)
        
        # Create a mapping from old to new labels
        for new_label, old_label in enumerate(sort_idx):
            new_labels[self.kmeans.labels_ == old_label] = new_label
        
        # Update the KMeans object with sorted centers and remapped labels
        self.kmeans.cluster_centers_ = new_centers
        self.kmeans.labels_ = new_labels
        
        # Store min and max for scaling
        self.X_min = energy.min()
        self.X_max = energy.max()
        
        # Calculate cluster rates using sorted centers
        self.cluster_rates = [
            float((center - self.X_min) / (self.X_max - self.X_min))
            for center in self.kmeans.cluster_centers_
        ]
        
        self.is_fitted = True
        return self
    
    def predict(self, energy_data, temp_data=None, return_soft=True):
        """
        Predict cluster labels and probabilities for new data.
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        energy = np.array(energy_data)
        
        # Remove weather dependency if temperature data is provided
        if temp_data is not None:
            if not hasattr(self, 'weather_params'):
                raise ValueError("Weather model not fitted. Provide temperature data during fitting.")
            temp = np.array(temp_data)
            energy = self._remove_weather_dependency(temp, energy)
        
        energy = energy.reshape(-1, 1)
        
        # Get predictions - they will automatically use the sorted centers
        labels = self.kmeans.predict(energy)
        
        if return_soft:
            # Calculate soft assignments - they will automatically use the sorted centers
            probabilities = self._calculate_soft_assignments(energy)
            return labels, probabilities
        
        return labels
    
    def plot_diagnostics(self, energy_data, temp_data=None, is_training=True):
        """Plot diagnostic figures for model inspection."""
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        energy = np.array(energy_data)
        
        # Create figure with different layouts based on whether we have temperature data
        if temp_data is not None:
            fig = plt.figure(figsize=(15, 10))
            
            # Plot weather dependency
            plt.subplot(221)
            temp = np.array(temp_data)
            plt.scatter(temp, energy, alpha=0.5,
                       label='Training Data' if is_training else 'Test Data')
            
            temp_range = np.linspace(min(temp), max(temp), 200)
            plt.plot(temp_range, self._piecewise_linear_multi(temp_range, *self.weather_params),
                    'r-', label='Fitted Model', linewidth=2)
            
            if hasattr(self, 'n_breaks'):
                for i, bp in enumerate(self.weather_params[:self.n_breaks]):
                    plt.axvline(x=bp, color='g', linestyle='--', alpha=0.5,
                              label='Breakpoints' if i == 0 else None)
            
            plt.xlabel('Temperature (°C)')
            plt.ylabel('Energy Consumption (kW)')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.title('Weather Dependency')
            
            # Use weather-normalized energy for KMeans plots
            energy = self._remove_weather_dependency(temp, energy)
            plt.subplot(222)
            plt.scatter(temp, energy, alpha=0.5)
            plt.xlabel('Temperature (°C)')
            plt.ylabel('Weather-Normalized Energy (kW)')
            plt.title('After Weather Dependency Removal')
            plt.grid(True, alpha=0.3)
            
            kmeans_subplot1, kmeans_subplot2 = 223, 224
        else:
            fig = plt.figure(figsize=(15, 5))
            kmeans_subplot1, kmeans_subplot2 = 121, 122
        
        # Plot distribution and cluster centers
        energy = energy.reshape(-1, 1)
        labels = self.predict(energy_data, temp_data, return_soft=False)
        
        plt.subplot(kmeans_subplot1)
        sns.histplot(data=energy, bins=50, stat='density', alpha=0.5)
        
        # Plot cluster centers (already sorted in self.kmeans.cluster_centers_)
        for i, center in enumerate(self.kmeans.cluster_centers_):
            plt.axvline(x=center, color=f'C{i}', linestyle='--',
                       label=f'Level {i+1}')
        
        plt.xlabel('Energy Consumption')
        plt.ylabel('Density')
        plt.legend()
        plt.title('Data Distribution and Cluster Centers')
        
        # Plot cluster assignments
        plt.subplot(kmeans_subplot2)
        energy_flat = energy.flatten()
        x_indices = np.arange(len(energy_flat))
        
        # Plot in order of increasing energy levels
        for i in range(self.n_components):
            mask = labels == i
            plt.scatter(x_indices[mask], energy_flat[mask],
                       label=f'Level {i+1}', alpha=0.6)
        
        plt.xlabel('Sample Index')
        plt.ylabel('Energy Consumption')
        plt.legend()
        plt.title('Cluster Assignments')
        
        plt.tight_layout()
        plt.show()
        
        # Print cluster statistics
        print("\nCluster Statistics:")
        for i in range(self.n_components):
            mask = labels == i
            print(f"\nLevel {i+1}:")
            print(f"  Center: {self.kmeans.cluster_centers_[i][0]:.2f}")
            print(f"  Size: {np.sum(mask)}")
            print(f"  Normalized Rate: {self.cluster_rates[i]:.2f}")
