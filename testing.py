import cv2
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

# Load trained model
model = load_model("best_model.h5")

# Define class names (same order as during training)
class_names = ['Bird-drop', 'Clean', 'Dusty', 'Electrical-damage',
               'Physical-Damage', 'Snow-Covered']

# Start webcam
cap = cv2.VideoCapture(0)   # 0 = default webcam, change if needed

plt.ion()  # Turn on interactive mode
fig, ax = plt.subplots()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Preprocess frame
    img = cv2.resize(frame, (224, 224))
    img_array = np.expand_dims(img, axis=0) / 255.0

    # Predict
    pred = model.predict(img_array, verbose=0)
    predicted_class = np.argmax(pred, axis=1)[0]
    label = class_names[predicted_class]

    # Overlay prediction on frame
    display_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    cv2.putText(display_frame, f"Prediction: {label}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # Show frame with matplotlib
    ax.imshow(display_frame)
    ax.set_title("Solar Panel Classification")
    ax.axis("off")
    plt.pause(0.001)
    ax.cla()  # clear axis for next frame

    # Stop if 'q' is pressed in terminal
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
plt.close()
