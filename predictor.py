# flow_predictor/predictor.py

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from utils.fft_tools import predict_with_fft
from utils.fractal_tools import multi_scale_peaks


def generate_prediction(data, n_days_ahead=30):
    """
    Combines FFT-based trend projection and fractal peaks to estimate future prices.
    """
    fft_pred = predict_with_fft(data, n_days_ahead)
    fractal_peaks = multi_scale_peaks(data)

    # Simple confidence band based on standard deviation of FFT residuals
    residuals = data.values - fft_pred[:len(data)]
    std_dev = np.std(residuals)

    upper_band = fft_pred + std_dev
    lower_band = fft_pred - std_dev

    return fft_pred, upper_band, lower_band, fractal_peaks


def plot_prediction(original_data, fft_pred, upper_band, lower_band, n_days_ahead=30):
    """
    Plots the actual data and the forecast with confidence bands.
    """
    plt.figure(figsize=(12, 6))
    plt.plot(original_data.index, original_data, label="Original", linewidth=2)

    forecast_index = pd.date_range(start=original_data.index[-1], periods=n_days_ahead + 1, freq='D')[1:]
    full_index = original_data.index.append(forecast_index)

    # Padding for full-length display
    padded_fft = np.concatenate([original_data.values, fft_pred[-n_days_ahead:]])
    padded_upper = np.concatenate([original_data.values, upper_band[-n_days_ahead:]])
    padded_lower = np.concatenate([original_data.values, lower_band[-n_days_ahead:]])

    plt.plot(full_index, padded_fft, label="Predicted (FFT)", linestyle='--')
    plt.fill_between(full_index, padded_upper, padded_lower, color='orange', alpha=0.3, label="Confidence Band")

    plt.title("FLOW-Like Forecast with Confidence Bands")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
