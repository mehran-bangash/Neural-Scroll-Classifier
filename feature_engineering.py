import pandas as pd

# 1. Load your master dataset
df = pd.read_csv("pulse_data.csv")

# 2. Select the scroll gaps (columns step_0 to step_19)
feature_columns = [f'step_{i}' for i in range(20)]
raw_data = df[feature_columns]

# 3. The Workaround for the 'axis' error:
# We Transpose (.T) to make columns become rows, calculate, then Transpose back
rolling_variance = raw_data.T.rolling(window=3).var().T

# 4. Show the results
print("--- RAW GAPS (First User) ---")
print(raw_data.iloc[0].values)

print("\n--- ENGINEERED SIGNAL (Rolling Variance) ---")
print(rolling_variance.iloc[0].values)