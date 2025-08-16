from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import numpy as np
from PIL import Image
import tensorflow as tf
from io import BytesIO

app = Flask(__name__, template_folder="templates", static_folder="static")
CORS(app)

# Load the model
try:
    model = tf.keras.models.load_model('best_model2.h5')
except Exception as e:
    print(f"Error loading model: {e}")
    exit(1)

class_names = ['Bird-drop', 'Clean', 'Dusty', 'Electrical-damage', 'Physical-Damage', 'Snow-Covered']

def preprocess_image(image):
    try:
        image = image.resize((224, 224))
        image_array = np.array(image) / 255.0
        image_array = np.expand_dims(image_array, axis=0)
        return image_array
    except Exception as e:
        raise ValueError(f"Error preprocessing image: {e}")

def predict(image):
    try:
        image_array = preprocess_image(image)
        predictions = model.predict(image_array, verbose=0)[0]
        predicted_class = np.argmax(predictions)
        confidence = float(predictions[predicted_class])
        probabilities = [float(p) for p in predictions]
        return {
            'prediction': class_names[predicted_class],
            'confidence': confidence,
            'probabilities': probabilities
        }
    except Exception as e:
        raise ValueError(f"Error during prediction: {e}")

@app.route("/")
def index():
    return render_template("index.html")

@app.route('/predict_image', methods=['POST'])
def predict_image():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part in the request'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    if not file.content_type in ['image/jpeg', 'image/png']:
        return jsonify({'error': 'Invalid file format. Please upload a JPEG or PNG image.'}), 400
    try:
        image = Image.open(BytesIO(file.read())).convert('RGB')
        result = predict(image)
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': f"Error processing image: {str(e)}"}), 500

@app.route('/predict_camera', methods=['POST'])
def predict_camera():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part in the request'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    if not file.content_type in ['image/jpeg', 'image/png']:
        return jsonify({'error': 'Invalid file format. Please upload a JPEG or PNG image.'}), 400
    try:
        image = Image.open(BytesIO(file.read())).convert('RGB')
        result = predict(image)
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': f"Error processing camera frame: {str(e)}"}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)


