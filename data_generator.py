# import numpy as np
# import pandas as pd
#
#
# def generate_user_data(label, mean_time, variance):
#     # This generates 20 scroll 'gaps' (in milliseconds)
#     # loc = the average time, scale = how much it varies (the noise)
#     data = np.random.normal(loc=mean_time, scale=variance, size=20)
#
#     # We ensure no negative time (time can't be less than 0)
#     data = np.clip(data, 100, 5000)
#     return data
#
#
# # --- THE EXPERIMENT ---
#
# # Focused User: Avg 1000ms gap, very little change (50ms variance)
# focused_user = generate_user_data("Focused", 1000, 50)
#
# # Distracted User: Avg 1000ms gap, but LOTS of change (800ms variance)
# distracted_user = generate_user_data("Distracted", 1000, 800)
#
# print(f"Focused Pattern: {focused_user[:5]}")  # Show first 5
# print(f"Distracted Pattern: {distracted_user[:5]}")

# The above code is use for single to analyze it is working or not


import numpy as np
import pandas as pd


def create_full_dataset(n_samples=1000):
    all_data = []

    for _ in range(n_samples // 2):
        # Generate Focused (Label: 0)
        focused = np.random.normal(loc=1000, scale=100, size=20)
        all_data.append(np.append(np.clip(focused, 100, 5000), 0))

        # Generate Distracted (Label: 1)
        distracted = np.random.normal(loc=800, scale=600, size=20)
        all_data.append(np.append(np.clip(distracted, 100, 5000), 1))

    # Create Columns: 20 time steps + 1 label
    columns = [f'step_{i}' for i in range(20)] + ['is_distracted']
    df = pd.DataFrame(all_data, columns=columns)

    # Save it!
    df.to_csv("pulse_data.csv", index=False)
    print("✅ Success! 'pulse_data.csv' created with 1,000 user patterns.")


create_full_dataset()














