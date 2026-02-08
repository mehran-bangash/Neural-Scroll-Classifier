DeepFlow AI: Neural Behavioral Engine 🧠

DeepFlow AI is a real-time behavioral classifier that distinguishes between Focused Engagement and Mindless Scrolling using physical touch physics. By bridging the gap between human kinetic movement and deep learning, the engine provides "Neural Insights" into user cognitive states.

🚀 Key Features

Physical Cognition Tracking: Analyzes micro-movements, velocity spikes, and scrolling rhythms.

Hybrid AI Architecture: Powered by a CNN-LSTM model trained on raw touch-physics datasets.

Edge Intelligence: Real-time inference using TensorFlow Lite (TFLite) directly on the device.

Aggregated Verdicts: Behavioral analysis averaged over 5-node session windows to ensure stability and accuracy.

🛠️ Tech Stack

AI/ML: Python, TensorFlow, Keras (CNN-LSTM Architecture).

Mobile: Flutter, Riverpod (State Management).

Inference: TFLite (On-device execution).

🧠 How It Works

Capture: The app tracks the delta of touch movement in pixels.

Normalize: Pixels are translated into a velocity vector ($0.0 - 1.0$).

Analyze: A sliding window of the last 20 movements is fed into the Neural Engine.

Predict: The model classifies the pattern as FOCUSED (rhythmic/slow) or DISTRACTED (erratic/fast).

📁 Repository Structure

/python_engine: Contains the model trainer, data generator, and converter scripts.

/pulse_model.tflite: The final exported weights for the mobile engine.

/flutter_app: The professional frontend implementation.

Developed for the intersection of Human-Computer Interaction (HCI) and Artificial Intelligence.
