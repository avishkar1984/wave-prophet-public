# utils/fft_tools.py

import numpy as np
from scipy import fft

def apply_fft(signal):
    """Applies FFT and returns frequency domain signal and frequencies."""
    N = len(signal)
    fft_vals = fft.fft(signal)
    freqs = np.fft.fftfreq(N)
    return freqs, fft_vals

def reconstruct_signal(freqs, fft_vals, keep_ratio=0.1):
    """Reconstruct signal keeping only a fraction of most powerful frequencies."""
    N = len(fft_vals)
    mask = np.abs(fft_vals) > np.sort(np.abs(fft_vals))[-int(N * keep_ratio)]
    filtered_fft = fft_vals * mask
    return np.real(fft.ifft(filtered_fft))

def predict_with_fft(data, n_days_ahead=30):
    """
    Uses Fast Fourier Transform to predict future values based on historical data patterns.
    
    Parameters:
    -----------
    data : pandas.Series or numpy.ndarray
        Historical time series data
    n_days_ahead : int
        Number of days to forecast ahead
        
    Returns:
    --------
    numpy.ndarray
        Array containing the original data plus n_days_ahead predictions
    """
    # Convert to numpy array if it's a pandas Series
    if hasattr(data, 'values'):
        values = data.values
    else:
        values = data
    
    # Get the length of the data
    n = len(values)
    
    # Perform FFT
    fft_result = fft.rfft(values)
    
    # Filter out noise (optional - keeping top 10% of frequencies)
    # This can be adjusted based on your specific data
    num_coeffs = len(fft_result)
    num_to_keep = int(num_coeffs * 0.1)  # Keep top 10% of frequencies
    
    # Sort frequencies by magnitude
    magnitudes = np.abs(fft_result)
    indices = np.argsort(magnitudes)[::-1]  # Sort in descending order
    
    # Create a mask to keep only the top frequencies
    mask = np.zeros(len(fft_result), dtype=bool)
    mask[indices[:num_to_keep]] = True
    
    # Apply the mask to filter frequencies
    filtered_fft = np.zeros_like(fft_result, dtype=complex)
    filtered_fft[mask] = fft_result[mask]
    
    # Extend the time series for prediction
    extended_values = np.zeros(n + n_days_ahead)
    extended_values[:n] = values
    
    # Inverse FFT to get the prediction
    prediction = fft.irfft(filtered_fft, n=n + n_days_ahead)
    
    return prediction

def analyze_frequency_components(data, top_n=5):
    """
    Analyzes the main frequency components in the time series data.
    
    Parameters:
    -----------
    data : pandas.Series or numpy.ndarray
        Historical time series data
    top_n : int
        Number of top frequency components to return
        
    Returns:
    --------
    list of tuples
        (frequency, amplitude, period) for the top frequency components
    """
    # Convert to numpy array if it's a pandas Series
    if hasattr(data, 'values'):
        values = data.values
    else:
        values = data
    
    n = len(values)
    
    # Perform FFT
    fft_result = fft.rfft(values)
    frequencies = fft.rfftfreq(n)
    
    # Calculate amplitudes
    amplitudes = np.abs(fft_result) / n
    
    # Sort by amplitude
    sorted_indices = np.argsort(amplitudes)[::-1]
    
    # Get top components (excluding DC component at index 0)
    components = []
    for i in sorted_indices[1:top_n+1]:  # Skip the first (DC) component
        freq = frequencies[i]
        amp = amplitudes[i]
        period = 1/freq if freq > 0 else float('inf')
        components.append((freq, amp, period))
    
    return components

def denoise_with_fft(data, keep_percent=10):
    """
    Denoises time series data by keeping only the most significant frequency components.
    
    Parameters:
    -----------
    data : pandas.Series or numpy.ndarray
        Historical time series data
    keep_percent : float
        Percentage of frequency components to keep (1-100)
        
    Returns:
    --------
    numpy.ndarray
        Denoised time series data
    """
    # Convert to numpy array if it's a pandas Series
    if hasattr(data, 'values'):
        values = data.values
    else:
        values = data
    
    # Perform FFT
    fft_result = fft.rfft(values)
    
    # Calculate number of coefficients to keep
    num_coeffs = len(fft_result)
    num_to_keep = max(1, int(num_coeffs * keep_percent / 100))
    
    # Sort frequencies by magnitude
    magnitudes = np.abs(fft_result)
    indices = np.argsort(magnitudes)[::-1]
    
    # Create a mask to keep only the top frequencies
    mask = np.zeros(len(fft_result), dtype=bool)
    mask[indices[:num_to_keep]] = True
    
    # Apply the mask to filter frequencies
    filtered_fft = np.zeros_like(fft_result, dtype=complex)
    filtered_fft[mask] = fft_result[mask]
    
    # Inverse FFT to get the denoised signal
    denoised = fft.irfft(filtered_fft, n=len(values))
    
    return denoised