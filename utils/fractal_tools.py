# utils/fractal_tools.py

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

def resample_series(series, window_size):
    """Resamples a series by averaging over non-overlapping windows."""
    trimmed = series[:len(series) - len(series) % window_size]
    reshaped = trimmed.values.reshape(-1, window_size)
    return pd.Series(reshaped.mean(axis=1))

def multi_scale_peaks(data, scales=[5, 10, 20], prominence_factor=0.05):
    """
    Identifies peaks at multiple time scales to detect fractal patterns.
    
    Parameters:
    -----------
    data : pandas.Series or numpy.ndarray
        Historical time series data
    scales : list
        List of window sizes to use for peak detection
    prominence_factor : float
        Factor to determine peak prominence threshold as a fraction of data range
        
    Returns:
    --------
    dict
        Dictionary with scales as keys and peak indices as values
    """
    # Convert to numpy array if it's a pandas Series
    if hasattr(data, 'values'):
        values = data.values
    else:
        values = data
    
    data_range = np.max(values) - np.min(values)
    prominence = prominence_factor * data_range
    
    peaks_by_scale = {}
    
    for scale in scales:
        # Use a rolling window to smooth the data at different scales
        if hasattr(data, 'rolling'):
            # If data is a pandas Series, use pandas rolling
            smoothed = data.rolling(window=scale, center=True).mean().values
        else:
            # Otherwise use a simple convolution for smoothing
            kernel = np.ones(scale) / scale
            smoothed = np.convolve(values, kernel, mode='same')
        
        # Find peaks in the smoothed data
        peak_indices, _ = find_peaks(smoothed, prominence=prominence)
        
        # Store the peak indices for this scale
        peaks_by_scale[scale] = peak_indices
    
    return peaks_by_scale

def hurst_exponent(data, max_lag=20):
    """
    Calculates the Hurst exponent to measure the long-term memory of a time series.
    H > 0.5 indicates persistent behavior (trend)
    H < 0.5 indicates anti-persistent behavior (mean-reverting)
    H = 0.5 indicates random walk
    
    Parameters:
    -----------
    data : pandas.Series or numpy.ndarray
        Historical time series data
    max_lag : int
        Maximum lag to consider
        
    Returns:
    --------
    float
        Hurst exponent
    """
    # Convert to numpy array if it's a pandas Series
    if hasattr(data, 'values'):
        values = data.values
    else:
        values = data
    
    # Calculate log returns
    returns = np.diff(np.log(values))
    
    # Remove NaN values
    returns = returns[~np.isnan(returns)]
    
    # Calculate the rescaled range for different lags
    lags = range(2, max_lag)
    rs_values = []
    
    for lag in lags:
        # Split returns into chunks of size lag
        chunks = len(returns) // lag
        if chunks == 0:
            continue
            
        # Reshape returns to calculate means over chunks
        values_array = returns[:chunks * lag].reshape((chunks, lag))
        
        # Calculate mean of each chunk
        chunk_means = values_array.mean(axis=1)
        
        # Calculate cumulative deviations from mean for each chunk
        deviations = values_array - chunk_means.reshape(-1, 1)
        cumulative_devs = deviations.cumsum(axis=1)
        
        # Calculate range (max - min) of cumulative deviations for each chunk
        ranges = cumulative_devs.max(axis=1) - cumulative_devs.min(axis=1)
        
        # Calculate standard deviation for each chunk
        stds = values_array.std(axis=1, ddof=1)
        
        # Calculate R/S values for each chunk (avoid division by zero)
        valid_chunks = stds > 0
        if not np.any(valid_chunks):
            continue
            
        rs = ranges[valid_chunks] / stds[valid_chunks]
        
        # Append the mean R/S value for this lag
        rs_values.append((lag, rs.mean()))
    
    if len(rs_values) <= 1:
        return 0.5  # Default to random walk if not enough data
        
    # Extract x and y values for regression
    x = np.log10([lag for lag, _ in rs_values])
    y = np.log10([rs for _, rs in rs_values])
    
    # Perform linear regression
    slope, _ = np.polyfit(x, y, 1)
    
    return slope

def fractal_dimension(data, eps_range=None, num_eps=20):
    """
    Estimates the fractal dimension of a time series using the box-counting method.
    
    Parameters:
    -----------
    data : pandas.Series or numpy.ndarray
        Historical time series data
    eps_range : tuple
        Range of box sizes to use (min, max)
    num_eps : int
        Number of box sizes to use
        
    Returns:
    --------
    float
        Estimated fractal dimension
    """
    # Convert to numpy array if it's a pandas Series
    if hasattr(data, 'values'):
        values = data.values
    else:
        values = data
    
    # Normalize the data to [0, 1]
    min_val = np.min(values)
    max_val = np.max(values)
    if max_val == min_val:
        return 1.0  # Flat line has dimension 1
        
    norm_values = (values - min_val) / (max_val - min_val)
    
    # Define the range of box sizes
    if eps_range is None:
        eps_min = 1.0 / len(norm_values)
        eps_max = 0.25  # Don't use boxes larger than 1/4 of the range
        eps_range = (eps_min, eps_max)
    
    # Generate logarithmically spaced box sizes
    epsilons = np.logspace(np.log10(eps_range[0]), np.log10(eps_range[1]), num_eps)
    
    # Count boxes for each epsilon
    counts = []
    for eps in epsilons:
        # Create a grid of boxes
        n_boxes = int(1.0 / eps)
        if n_boxes == 0:
            continue
            
        # Count occupied boxes
        box_indices = np.floor(norm_values / eps).astype(int)
        unique_boxes = np.unique(box_indices)
        counts.append((eps, len(unique_boxes)))
    
    if len(counts) <= 1:
        return 1.0  # Default to line if not enough data
        
    # Extract x and y values for regression
    x = np.log([eps for eps, _ in counts])
    y = np.log([count for _, count in counts])
    
    # Perform linear regression
    slope, _ = np.polyfit(x, y, 1)
    
    # The fractal dimension is the negative of the slope
    return -slope

def detect_self_similarity(data, window_sizes=[10, 20, 50, 100]):
    """
    Detects self-similarity in the time series by comparing statistical properties
    at different time scales.
    
    Parameters:
    -----------
    data : pandas.Series
        Historical time series data
    window_sizes : list
        List of window sizes to use for resampling
        
    Returns:
    --------
    dict
        Dictionary with metrics of self-similarity
    """
    if not isinstance(data, pd.Series):
        data = pd.Series(data)
    
    results = {}
    
    # Original series statistics
    orig_mean = data.mean()
    orig_std = data.std()
    orig_skew = data.skew()
    
    # Compare statistics at different scales
    scale_stats = []
    for window in window_sizes:
        resampled = resample_series(data, window)
        if len(resampled) < 3:  # Need at least 3 points for skewness
            continue
            
        scale_stats.append({
            'window': window,
            'mean': resampled.mean(),
            'std': resampled.std(),
            'skew': resampled.skew(),
            'mean_ratio': resampled.mean() / orig_mean if orig_mean != 0 else float('inf'),
            'std_ratio': resampled.std() / orig_std if orig_std != 0 else float('inf'),
        })
    
    # Calculate consistency of statistical properties across scales
    if scale_stats:
        mean_ratios = [stat['mean_ratio'] for stat in scale_stats if not np.isinf(stat['mean_ratio'])]
        std_ratios = [stat['std_ratio'] for stat in scale_stats if not np.isinf(stat['std_ratio'])]
        
        results['mean_consistency'] = np.std(mean_ratios) if mean_ratios else float('nan')
        results['std_consistency'] = np.std(std_ratios) if std_ratios else float('nan')
        results['self_similarity_score'] = 1.0 / (1.0 + results['mean_consistency'] + results['std_consistency'])
    else:
        results['self_similarity_score'] = 0.0
    
    return results