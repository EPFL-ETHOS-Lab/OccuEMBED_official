import pandas as pd
import numpy as np

import pandas as pd
import numpy as np
from scipy.optimize import curve_fit
from sklearn.preprocessing import MinMaxScaler
import pandas as pd
import numpy as np
from scipy.optimize import curve_fit
from sklearn.preprocessing import MinMaxScaler

class NaiveLinearOccupancy:
    """
    A class for estimating occupancy levels from energy metering data using linear transformation.
    Supports both direct occupant-driven loads and mixed loads with weather dependency.
    """
    def __init__(self, max_occu, upper_quant=0.95, lower_quant=0.02):
        """
        Initialize the model.
        """
        self.max_occu = max_occu
        self.upper_quant = upper_quant
        self.lower_quant = lower_quant
        self.scaler = MinMaxScaler()
        self.is_fitted = False
        
    def _piecewise_linear_multi(self, x, *params):
        """
        Piecewise linear function with multiple breakpoints.
        """
        n_breaks = self.n_breaks  # Use stored number of breakpoints
        breaks = params[:n_breaks]   # Temperature breakpoints
        slopes = params[n_breaks:-1] # Slopes for each segment
        base = params[-1]           # Base load
        
        # Sort breakpoints and corresponding slopes
        if n_breaks > 1:
            sorted_idx = np.argsort(breaks)
            breaks = np.array(breaks)[sorted_idx]
            slopes = np.array(slopes)[sorted_idx]
        
        # Initialize result with base load
        result = np.full_like(x, base, dtype=float)
        
        # Add contribution from each segment
        prev_break = None
        for i, (break_point, slope) in enumerate(zip(breaks, slopes)):
            if prev_break is None:
                # First segment
                mask = x < break_point
                result[mask] += slope * (x[mask] - break_point)
            else:
                # Middle segments
                mask = (x >= prev_break) & (x < break_point)
                result[mask] += slope * (x[mask] - break_point)
            prev_break = break_point
        
        # Last segment
        if len(breaks) > 0:  # Check if we have any breakpoints
            mask = x >= breaks[-1]
            result[mask] += slopes[-1] * (x[mask] - breaks[-1])
        
        return result

    def _fit_weather_dependency(self, temp, energy, n_breaks=2):
        """
        Fit piecewise linear model with multiple breakpoints to capture weather-dependent loads.
        """
        self.n_breaks = n_breaks
        
        # Sort temperature and energy data
        sort_idx = np.argsort(temp)
        temp_sorted = temp[sort_idx]
        energy_sorted = energy[sort_idx]
        
        # Calculate percentile-based initial breakpoints
        percentiles = np.linspace(20, 80, n_breaks)  # Use percentiles between 20 and 80
        initial_breaks = [np.percentile(temp, p) for p in percentiles]
        
        # Calculate initial slopes using local linear regression
        initial_slopes = []
        # Use array_split instead of split to handle uneven divisions
        temp_segments = np.array_split(temp_sorted, n_breaks + 1)  # n_breaks + 1 segments
        energy_segments = np.array_split(energy_sorted, n_breaks + 1)
        
        for t_seg, e_seg in zip(temp_segments, energy_segments):
            if len(t_seg) > 1:
                slope, _ = np.polyfit(t_seg, e_seg, 1)
                initial_slopes.append(slope)
            else:
                initial_slopes.append(0)
        
        # Initial base load (use 10th percentile of energy)
        initial_base = np.percentile(energy, 10)
        
        # Combine all initial parameters
        p0 = initial_breaks + initial_slopes + [initial_base]
        
        # Set more relaxed bounds
        temp_min, temp_max = np.min(temp), np.max(temp)
        energy_min, energy_max = np.min(energy), np.max(energy)
        
        # Bounds for breakpoints: must be within temperature range
        # but with some margin to avoid edge effects
        temp_margin = 0.1 * (temp_max - temp_min)
        breaks_bounds = [(temp_min + temp_margin, temp_max - temp_margin)] * n_breaks
        
        # Bounds for slopes: calculate based on data range
        max_slope = 2 * (energy_max - energy_min) / (temp_max - temp_min)
        slopes_bounds = [(-max_slope, max_slope)] * (n_breaks + 1)
        
        # Bounds for base load
        base_bounds = [(energy_min, energy_max)]
        
        bounds = (
            [b[0] for b in breaks_bounds + slopes_bounds + base_bounds],
            [b[1] for b in breaks_bounds + slopes_bounds + base_bounds]
        )
        
        try:
            # Fit the model with different initial guesses if first attempt fails
            success = False
            for attempt in range(3):  # Try up to 3 different initializations
                try:
                    self.weather_params, pcov = curve_fit(
                        self._piecewise_linear_multi, 
                        temp, 
                        energy, 
                        p0=p0,
                        bounds=bounds,
                        maxfev=20000,  # Increase maximum iterations
                        method='trf'   # Use trust region reflective algorithm
                    )
                    success = True
                    break
                except Exception as e:
                    if attempt < 2:  # If not last attempt
                        # Modify initial parameters slightly
                        p0 = [p + np.random.normal(0, abs(p)*0.1) for p in p0]
                        continue
                    raise e
            
            if success:
                # Print results
                print("\nSuccessfully fitted multi-segment piecewise linear model")
                print(f"Number of breakpoints: {n_breaks}")
                print("\nBreakpoints (°C):")
                for i, bp in enumerate(sorted(self.weather_params[:n_breaks])):
                    print(f"  Breakpoint {i+1}: {bp:.2f}")
                print("\nSlopes (kW/°C):")
                for i, slope in enumerate(self.weather_params[n_breaks:-1]):
                    print(f"  Segment {i+1}: {slope:.2f}")
                print(f"\nBase load: {self.weather_params[-1]:.2f} kW")
                
                # Calculate R-squared to assess fit quality
                y_pred = self._piecewise_linear_multi(temp, *self.weather_params)
                r2 = 1 - np.sum((energy - y_pred)**2) / np.sum((energy - np.mean(energy))**2)
                print(f"\nR-squared: {r2:.4f}")
                
        except Exception as e:
            print(f"Warning: Could not fit multi-segment model ({str(e)}). Using simple linear fit.")
            # Fallback to simple linear fit
            self.n_breaks = 1
            z = np.polyfit(temp, energy, 1)
            self.weather_params = [np.median(temp), z[0], z[0], z[1]]
        
    def _remove_weather_dependency(self, temp, energy):
        """
        Remove weather-dependent loads from total energy consumption.
        """
        if not hasattr(self, 'weather_params'):
            raise ValueError("Model not fitted. Call fit() first.")
        
        weather_load = self._piecewise_linear_multi(temp, *self.weather_params)
        return energy - weather_load + np.median(weather_load)
    
    def fit(self, train_energy, train_temp=None, n_breaks=5):
        """
        Fit the model using training data.
        
        Parameters:
        -----------
        train_energy : array-like
            Training energy consumption data
        train_temp : array-like, optional
            Training temperature data for weather-dependent load separation
        """
        # Convert inputs to numpy arrays
        energy = np.array(train_energy)
        
        # If temperature data is provided, fit weather dependency
        if train_temp is not None:
            print("Fitting weather dependency model...")
            temp = np.array(train_temp)
            self._fit_weather_dependency(temp, energy, n_breaks)
            energy = self._remove_weather_dependency(temp, energy)
        
        # Calculate and store normalization parameters from training data
        self.y_max = np.max(energy)
        self.y_min = np.min(energy)
        self.quant_upper = np.quantile(energy, self.upper_quant)
        self.quant_lower = np.quantile(energy, self.lower_quant)
        
        self.is_fitted = True
        return self
    
    def predict(self, test_energy, test_temp=None):
        """
        Predict occupancy levels for test data.
        
        Parameters:
        -----------
        test_energy : array-like
            Test energy consumption data
        test_temp : array-like, optional
            Test temperature data for weather-dependent load separation
            
        Returns:
        --------
        tuple
            (occupancy_minmax, occupancy_quant) - Occupancy predictions using 
            min-max and quantile normalization
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
            
        # Convert inputs to numpy arrays
        energy = np.array(test_energy)
        
        # If temperature data is provided, remove weather dependency
        if test_temp is not None:
            if not hasattr(self, 'weather_params'):
                raise ValueError("Weather dependency model not fitted. Provide temperature data during fitting.")
            temp = np.array(test_temp)
            energy = self._remove_weather_dependency(temp, energy)
        
        # Calculate occupancy using both methods
        occu_norm_minmax = (energy - self.y_min) / (self.y_max - self.y_min) * self.max_occu
        occu_norm_quant = (energy - self.quant_lower) / (self.quant_upper - self.quant_lower) * self.max_occu
        
        # Clip values to valid range
        occu_norm_minmax = np.clip(occu_norm_minmax, 0, self.max_occu)
        occu_norm_quant = np.clip(occu_norm_quant, 0, self.max_occu)
        
        return occu_norm_minmax, occu_norm_quant
    
    def plot_diagnostics(self, energy_data, temp_data=None, is_training=True):
        """
        Plot diagnostic figures for model inspection.
        """
        import matplotlib.pyplot as plt
        
        if temp_data is not None and hasattr(self, 'weather_params'):
            # Plot weather dependency
            plt.figure(figsize=(15, 5))
            plt.subplot(121)
            
            # Scatter plot of actual data
            plt.scatter(temp_data, energy_data, alpha=0.5, 
                    label='Training Data' if is_training else 'Test Data')
            
            # Plot fitted model with higher resolution
            temp_range = np.linspace(min(temp_data), max(temp_data), 200)
            plt.plot(temp_range, self._piecewise_linear_multi(temp_range, *self.weather_params), 
                    'r-', label='Fitted Model', linewidth=2)
            
            # Add vertical lines for breakpoints
            if hasattr(self, 'n_breaks'):
                for i, bp in enumerate(self.weather_params[:self.n_breaks]):
                    plt.axvline(x=bp, color='g', linestyle='--', alpha=0.5,
                            label='Breakpoints' if i == 0 else None)
            
            plt.xlabel('Temperature (°C)')
            plt.ylabel('Energy Consumption (kW)')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            # Plot residuals
            plt.subplot(122)
            cleaned_energy = self._remove_weather_dependency(temp_data, energy_data)
            plt.scatter(temp_data, cleaned_energy, alpha=0.5)
            plt.xlabel('Temperature (°C)')
            plt.ylabel('Weather-Normalized Energy (kW)')
            plt.title('After Weather Dependency Removal')
            plt.grid(True, alpha=0.3)
            
        plt.tight_layout()
        plt.show()

