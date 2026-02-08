import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# 1. LOAD CLEAN REAL DATA
real_df = pd.read_csv('scrolling_data_clean.csv', header=None)
real_X = real_df.values
# Label 1 for Focus (avg < 0.35), 0 for Distraction (avg >= 0.35)
real_y = np.array([1.0 if np.mean(row) < 0.35 else 0.0 for row in real_X])

# 2. SPLIT REAL DATA (Save 20% for pure real-world validation)
X_train_real, X_val_real, y_train_real, y_val_real = train_test_split(
    real_X, real_y, test_size=0.2, random_state=42
)

# 3. GENERATE SYNTHETIC DATA (To boost training size)
def generate_synthetic(samples=5000, seq_len=20):
    X, y = [], []
    for _ in range(samples):
        if np.random.random() > 0.5:
            X.append(np.clip(np.random.normal(0.15, 0.1, seq_len), 0, 1)) # Focused
            y.append(1.0)
        else:
            X.append(np.random.uniform(0.4, 0.95, seq_len)) # Distracted
            y.append(0.0)
    return np.array(X), np.array(y)

X_synth, y_synth = generate_synthetic()

# 4. COMBINE SYNTHETIC + REAL FOR TRAINING
X_train_final = np.vstack([X_train_real, X_synth]).reshape(-1, 20, 1)
y_train_final = np.concatenate([y_train_real, y_synth])

# 5. BUILD & TRAIN (Validating ONLY on Real Data)
# Note: unroll=True is the fix for the TFLite conversion error
model = models.Sequential([
    layers.Input(shape=(20, 1)),
    layers.Conv1D(64, 3, activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.LSTM(64, return_sequences=True, unroll=True),
    layers.LSTM(32, unroll=True),
    layers.Dropout(0.4),
    layers.Dense(16, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Train on Hybrid, Validate on Real
print("🚀 Starting Hybrid Training...")
history = model.fit(X_train_final, y_train_final,
          epochs=50, batch_size=32,
          validation_data=(X_val_real.reshape(-1, 20, 1), y_val_real),
          callbacks=[tf.keras.callbacks.EarlyStopping(patience=7, restore_best_weights=True)])

# 6. VISUALIZATION - MODEL GRAPHS
plt.figure(figsize=(12, 4))

# Plot Accuracy
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy (Real Data)')
plt.title('Model Accuracy')
plt.legend()

# Plot Loss
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss (Real Data)')
plt.title('Model Loss')
plt.legend()
plt.show()

# 7. CONFUSION MATRIX
y_pred = model.predict(X_val_real.reshape(-1, 20, 1))
y_pred_classes = (y_pred > 0.5).astype(int)

cm = confusion_matrix(y_val_real, y_pred_classes)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Distracted', 'Focused'], yticklabels=['Distracted', 'Focused'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix (Real User Data)')
plt.show()

print("\nDetailed Report:")
print(classification_report(y_val_real, y_pred_classes))

# 8. EXPORT TO TFLITE
# We enable SELECT_TF_OPS to ensure full compatibility
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.target_spec.supported_ops = [
    tf.lite.OpsSet.TFLITE_BUILTINS, # Default TFLite ops
    tf.lite.OpsSet.SELECT_TF_OPS  # Support for missing ops
]
converter._experimental_lower_tensor_list_ops = False

try:
    tflite_model = converter.convert()
    with open('pulse_model.tflite', 'wb') as f:
        f.write(tflite_model)
    print("✅ Model converted and exported to pulse_model.tflite successfully.")
except Exception as e:
    print(f"❌ Conversion failed: {e}")