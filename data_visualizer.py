import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load your newly created data
df = pd.read_csv("pulse_data.csv")

# 2. Get the first user of each type
focused_user = df[df['is_distracted'] == 0].iloc[0, :-1]
distracted_user = df[df['is_distracted'] == 1].iloc[0, :-1]

# 3. Create the Plot
plt.figure(figsize=(10, 5))
plt.plot(focused_user.values, label="Focused User (Steady)", marker='o', color='green')
plt.plot(distracted_user.values, label="Distracted User (Erratic)", marker='x', color='red')

plt.title("Rhythm Analysis: Focused vs Distracted")
plt.xlabel("Scroll Number")
plt.ylabel("Time Gap (ms)")
plt.legend()
plt.show()