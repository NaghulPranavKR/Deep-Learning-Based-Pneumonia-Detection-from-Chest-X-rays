import tensorflow as tf
import numpy as np
import cv2
import os

# Load the trained model
model = tf.keras.models.load_model("model/pneumonia_model.h5")

# Path to the test image
image_path = "test_images/example1.jpg"

# Check if file exists
if not os.path.exists(image_path):
    print(f"[ERROR] File not found: {image_path}")
    exit()

# Read and preprocess the image
img = cv2.imread(image_path)
if img is None:
    print(f"[ERROR] Could not read image: {image_path}")
    exit()

# Resize and normalize
resized = cv2.resize(img, (128, 128)) / 255.0
input_image = np.expand_dims(resized, axis=0)

# Make prediction
pred = model.predict(input_image)[0][0]
label = "PNEUMONIA DETECTED" if pred >= 0.5 else "NORMAL"
confidence = pred if pred >= 0.5 else 1 - pred

# Display result on the image
color = (0, 0, 255) if label == "PNEUMONIA DETECTED" else (0, 255, 0)
text = f"{label} ({confidence:.2%})"

# Draw a background rectangle and overlay text
cv2.rectangle(img, (10, 30), (500, 70), (255, 255, 255), -1)
cv2.putText(img, text, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

# Show image with prediction
cv2.imshow("Prediction", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
