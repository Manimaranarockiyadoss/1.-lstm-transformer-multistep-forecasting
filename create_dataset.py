import numpy as np
import pandas as pd

"""
Generates a synthetic multivariate time series dataset for multi-step forecasting.
- 1500 timesteps
- 5 input features + 1 target: energy
"""

np.random.seed(42)

n_steps = 1500

time = np.arange(n_steps)

# Base seasonal pattern (daily/weekly style)
seasonal_1 = 10 * np.sin(time / 20.0)
seasonal_2 = 5 * np.sin(time / 50.0)

trend = 0.02 * time
noise = np.random.normal(0, 2, size=n_steps)

energy = 50 + trend + seasonal_1 + seasonal_2 + noise

# Exogenous features
temp = 25 + 7 * np.sin(time / 30.0) + np.random.normal(0, 1, n_steps)
humidity = 60 + 10 * np.sin(time / 40.0 + 1.0)
events = np.random.choice([0, 1], size=n_steps, p=[0.8, 0.2])
load = 80 + 0.03 * time + 3 * np.sin(time / 15.0) + np.random.normal(0, 1.5, n_steps)

df = pd.DataFrame({
    "time": time,
    "energy": energy,
    "temp": temp,
    "humidity": humidity,
    "events": events,
    "load": load
})

df.to_csv("synthetic_energy.csv", index=False)
print("Saved synthetic_energy.csv with shape:", df.shape)
