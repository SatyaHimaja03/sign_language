import os
import tensorflow as tf
assert tf.__version__.startswith('2')
from mediapipe_model_maker import gesture_recognizer
import matplotlib.pyplot as plt

# 1. Setup paths
dataset_path = "dataset"
model_export_path = "custom_gesture.task"

print(f"Loading dataset from: {dataset_path}")
print("Make sure you have placed your photos in folders inside that directory (e.g. dataset/A/, dataset/Hello/)")

# 2. Load the dataset
# MediaPipe model maker automatically labels the images based on the subfolder names.
try:
    data = gesture_recognizer.Dataset.from_folder(
        dirname=dataset_path,
        hparams=gesture_recognizer.HandDataPreprocessingParams()
    )
except ValueError as e:
    print(f"\n[ERROR] Failed to load dataset: {e}")
    print("WARNING: You must put at least 1 image into the gesture folders before running this script!")
    exit(1)

# Split dataset into training (80%) and validation (20%)
train_data, validation_data = data.split(0.8)
print(f"Training data size: {len(train_data)}")
print(f"Validation data size: {len(validation_data)}")

# 3. Train Model
# Configure options: 
# default model architecture is efficientnet_lite0
hparams = gesture_recognizer.HParams(
    epochs=10, 
    batch_size=2,
    learning_rate=0.001
)
options = gesture_recognizer.GestureRecognizerOptions(hparams=hparams)

print("\nStarting model training...")
# Train the model
model = gesture_recognizer.GestureRecognizer.create(
    train_data=train_data,
    validation_data=validation_data,
    options=options
)
print("Model training complete.")

# 4. Evaluate the model
loss, acc = model.evaluate(validation_data, batch_size=2)
print(f"Validation accuracy: {acc * 100:.2f}%")

# 5. Export The Model
print(f"Exporting model to {model_export_path}...")
model.export_model(model_export_path)
print("Export complete. You can now use the 'custom_gesture.task' file in your Javascript frontend!")
