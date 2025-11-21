# Time Series Forecasting with LSTM and Transformer (Multi-step)

This project compares a stacked LSTM sequence-to-sequence model and a Transformer-based sequence-to-sequence model for **multi-step forecasting** on a synthetic multivariate time series dataset.

## Files

- `create_dataset.py` – generates a synthetic energy-consumption dataset with 1500+ timesteps and 5 features.
- `lstm_model.py` – defines an encoder–decoder LSTM model for multi-step forecasting.
- `transformer_model.py` – defines a Transformer encoder–decoder model with positional encoding.
- `train_and_evaluate.py` – prepares data, trains both models, and reports RMSE/MAE on a held-out test set.

## How to Run

1. Generate data:
   ```bash
   python create_dataset.py
