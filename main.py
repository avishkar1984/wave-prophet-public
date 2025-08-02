# flow_predictor/main.py

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
from prophet import Prophet

def evaluate_prediction(actual, predicted):
    """Calculate accuracy metrics for the prediction"""
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mape = np.mean(np.abs((actual - predicted) / actual)) * 100
    return {
        'MAE': mae,
        'RMSE': rmse,
        'MAPE': mape
    }

def main():
    # Load the Bitcoin USD data
    # Load the original price data
    data = pd.read_csv('data/btcusd_original_daily.csv', index_col='Date', parse_dates=True)
    price_series = data['Close']

    # Fill NaN values in regressors with 0 (or a more appropriate strategy)
    for col in ['volume', 'high', 'low']:
        if col in data.columns:
            data[col] = data[col].fillna(0)

    # Add lagged features for price and other regressors
    # Add lags for Close price
    data['close_lag1'] = price_series.shift(1)
    data['close_lag2'] = price_series.shift(2)
    data['close_lag3'] = price_series.shift(3)
    data['close_lag7'] = price_series.shift(7)  # One week lag

    # Add price changes (returns)
    data['price_change_1d'] = data['Close'].pct_change(1)
    data['price_change_3d'] = data['Close'].pct_change(3)
    data['price_change_7d'] = data['Close'].pct_change(7)

    # Add rolling statistics
    data['rolling_mean_7d'] = data['Close'].rolling(window=7).mean()
    data['rolling_std_7d'] = data['Close'].rolling(window=7).std()

    # Add lagged features for other regressors if they exist
    for col in ['volume', 'high', 'low']:
        if col in data.columns:
            data[f'{col}_lag1'] = data[col].shift(1)
            data[f'{col}_lag2'] = data[col].shift(2)
            data[f'{col}_lag7'] = data[col].shift(7)

            # Add rolling statistics for the regressor
            data[f'{col}_rolling_mean_7d'] = data[col].rolling(window=7).mean()

    # Fill NaN values created by lagging and rolling operations
    data = data.fillna(method='bfill').fillna(0)

    print(f"Loaded {len(price_series)} days of BTC-USD price data")
    print(f"Added {len(data.columns) - 1} features for prediction")

    # Define the minimum number of data points required for initial training
    min_train_size = len(price_series) - 90  # e.g., 1 year of data
    
    if len(price_series) < min_train_size + 1:
        print(f"Not enough data for rolling prediction. Need at least {min_train_size + 1} days.")
        return
    
    # Lists to store rolling predictions and actual values
    all_predictions = []
    all_actuals = []
    prediction_dates = []
    
    # Start rolling prediction from min_train_size + 1 day
    # The loop will go up to the second to last day, as we predict one day ahead
    for i in range(min_train_size, len(price_series) - 1):
        # Prepare data for Prophet
        current_train_df = pd.DataFrame({'ds': price_series.index[:i+1], 'y': price_series.values[:i+1]})
        
        # Add all the engineered features to the training data
        feature_columns = [col for col in data.columns if col != 'Close']
        for col in feature_columns:
            current_train_df[col] = data[col].iloc[:i+1].values
        
        # Initialize and fit Prophet model
        model = Prophet(daily_seasonality=True, weekly_seasonality=True, yearly_seasonality=True)
        
        # Add all features as regressors
        for col in feature_columns:
            model.add_regressor(col)
        
        model.fit(current_train_df)
        
        # Create future dataframe for one day ahead
        future = model.make_future_dataframe(periods=1, include_history=False)
        
        # Add features to the future dataframe
        # For lagged features, we need to use the appropriate values
        # For example, for day i+1 prediction:
        # - close_lag1 should be the Close value of day i
        # - close_lag2 should be the Close value of day i-1
        # and so on
        
        # Set the future values for each feature
        for col in feature_columns:
            if col.endswith('_lag1'):
                # For lag1 features, use the current day's value (i)
                base_col = col.replace('_lag1', '')
                if base_col == 'close':
                    future[col] = price_series.iloc[i]
                else:
                    future[col] = data[base_col].iloc[i]
            elif col.endswith('_lag2'):
                # For lag2 features, use the day before's value (i-1)
                base_col = col.replace('_lag2', '')
                if base_col == 'close':
                    future[col] = price_series.iloc[i-1] if i > 0 else 0
                else:
                    future[col] = data[base_col].iloc[i-1] if i > 0 else 0
            elif col.endswith('_lag3'):
                # For lag3 features, use the value from (i-2)
                base_col = col.replace('_lag3', '')
                if base_col == 'close':
                    future[col] = price_series.iloc[i-2] if i > 1 else 0
                else:
                    future[col] = data[base_col].iloc[i-2] if i > 1 else 0
            elif col.endswith('_lag7'):
                # For lag7 features, use the value from (i-6)
                base_col = col.replace('_lag7', '')
                if base_col == 'close':
                    future[col] = price_series.iloc[i-6] if i > 5 else 0
                else:
                    future[col] = data[base_col].iloc[i-6] if i > 5 else 0
            elif col.startswith('price_change_'):
                # For price changes, calculate them based on available data
                days = int(col.split('_')[-1][:-1])  # Extract the number of days
                if i >= days:
                    future[col] = (price_series.iloc[i] - price_series.iloc[i-days]) / price_series.iloc[i-days]
                else:
                    future[col] = 0
            elif col.endswith('_rolling_mean_7d') or col.endswith('_rolling_std_7d'):
                # For rolling statistics, use the value from day i
                future[col] = data[col].iloc[i]
            else:
                # For any other features, use the value from day i
                future[col] = data[col].iloc[i]
        
        # Make prediction
        forecast = model.predict(future)
        one_day_prediction = forecast['yhat'].iloc[0]
        
        # The actual value for the next day (which we are trying to predict)
        current_actual = price_series.iloc[i+1]
        
        # Store the prediction and actual value
        all_predictions.append(one_day_prediction)
        all_actuals.append(current_actual)
        prediction_dates.append(price_series.index[i+1])
        
        print(f"Predicting for {price_series.index[i+1].strftime('%Y-%m-%d')}: Actual=${current_actual:.2f}, Predicted=${one_day_prediction:.2f})")
        
    # Calculate direction accuracy
    correct_direction_predictions = 0
    for j in range(len(all_predictions)):
        current_day_price = price_series.iloc[min_train_size + j]
        predicted_direction = np.sign(all_predictions[j] - current_day_price)
        actual_direction = np.sign(all_actuals[j] - current_day_price)
        
        if predicted_direction == actual_direction:
            correct_direction_predictions += 1
            
    direction_accuracy = (correct_direction_predictions / len(all_predictions)) * 100 if len(all_predictions) > 0 else 0
    print(f"\nDirection Prediction Accuracy: {direction_accuracy:.2f}%")

    # Convert lists to pandas Series for evaluation and plotting
    all_predictions_series = pd.Series(all_predictions, index=prediction_dates)
    all_actuals_series = pd.Series(all_actuals, index=prediction_dates)
    
    # Calculate accuracy metrics for rolling predictions
    metrics = evaluate_prediction(all_actuals_series.values, all_predictions_series.values)
    
    print("\nRolling Prediction Accuracy Metrics:")
    print(f"Mean Absolute Error (MAE): ${metrics['MAE']:.2f}")
    print(f"Root Mean Squared Error (RMSE): ${metrics['RMSE']:.2f}")
    print(f"Mean Absolute Percentage Error (MAPE): {metrics['MAPE']:.2f}%")
    
    # Plotting the rolling predictions
    plt.figure(figsize=(16, 8))
    plt.plot(price_series.index, price_series, label='Historical Data', color='blue', alpha=0.7)
    plt.plot(all_actuals_series.index, all_actuals_series, label='Actual Future Values', color='green', linewidth=2)
    plt.plot(all_predictions_series.index, all_predictions_series, label='Rolling One-Day-Ahead Predictions', color='red', linestyle='--', linewidth=2)
    
    plt.title('BTC-USD Rolling One-Day-Ahead Price Predictions (Prophet)')
    plt.xlabel('Date')
    plt.ylabel('Price (USD)')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
    
    # Optional: Plotting residuals
    residuals = all_actuals_series - all_predictions_series
    plt.figure(figsize=(16, 6))
    plt.plot(residuals.index, residuals, label='Prediction Residuals', color='purple', alpha=0.7)
    plt.axhline(0, color='black', linestyle='--', linewidth=0.8)
    plt.title('Rolling Prediction Residuals (Actual - Predicted)')
    plt.xlabel('Date')
    plt.ylabel('Residual')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
    
    # Optional: Distribution of residuals
    plt.figure(figsize=(8, 6))
    plt.hist(residuals, bins=50, color='skyblue', edgecolor='black')
    plt.title('Distribution of Rolling Prediction Residuals')
    plt.xlabel('Residual Value')
    plt.ylabel('Frequency')
    plt.grid(True)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
