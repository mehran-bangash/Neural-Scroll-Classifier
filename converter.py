import tensorflow as tf

# 1. Load the trained brain
model = tf.keras.models.load_model('pulse_model.h5')

# 2. Convert to TFLite (Mobile Format)
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

# 3. Save the file
with open('pulse_model.tflite', 'wb') as f:
    f.write(tflite_model)

print("✅ pulse_model.tflite is created! You can now move this to your Flutter project.")