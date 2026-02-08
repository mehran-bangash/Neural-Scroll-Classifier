import pandas as pd

# 1. Use header=None and on_bad_lines='skip' to bypass rows with extra commas (like line 1340)
try:
    df = pd.read_csv('scrolling_data.csv', header=None, on_bad_lines='skip')
except Exception as e:
    print(f"❌ Error loading file: {e}")
    df = pd.DataFrame()

if not df.empty:
    # 2. Drop any rows with missing values
    df.dropna(inplace=True)

    # 3. Ensure every row is exactly 20 columns wide
    # This double-checks that only perfect sequences are kept
    df = df[df.apply(lambda x: len(x) == 20, axis=1)]

    # 4. Save without index or headers for the TFLite Trainer
    df.to_csv('scrolling_data_clean.csv', index=False, header=False)

    print(f"✅ Data cleaned. Final Shape: {df.shape}")
else:
    print("⚠️ No data was loaded. Please check your CSV file.")