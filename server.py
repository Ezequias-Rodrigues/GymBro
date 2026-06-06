import os
import cv2
import numpy as np
import base64
from flask import Flask, request, jsonify
from flask_cors import CORS
from tensorflow.keras.models import load_model
from PIL import Image
import io
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes


class TeachableMachineClassifier:
    def __init__(self, model_path, labels_path):
        """
        Initialize the Teachable Machine model
        """
        try:
            # Load the Keras model
            self.model = load_model(model_path, compile=False)
            logger.info(f"Model loaded from {model_path}")

            # Load labels
            with open(labels_path, 'r') as f:
                self.labels = [line.strip() for line in f.readlines()]
            logger.info(f"Labels loaded: {self.labels}")

            # Target image size for Teachable Machine models
            self.input_size = 224  # Default for Teachable Machine
            self.confidence_threshold = 0.5

        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise

    def preprocess_image(self, image_data):
        """
        Preprocess image for Teachable Machine model
        Supports different input formats (base64, numpy array, file)
        """
        try:
            # Handle base64 encoded image
            if isinstance(image_data, str):
                if image_data.startswith('data:image'):
                    # Remove data URL prefix
                    image_data = image_data.split(',')[1]
                # Decode base64
                image_bytes = base64.b64decode(image_data)
                image = Image.open(io.BytesIO(image_bytes))
                image = np.array(image)
            else:
                image = image_data

            # Convert BGR to RGB if needed (OpenCV format)
            if isinstance(image, np.ndarray):
                if len(image.shape) == 3 and image.shape[2] == 3:
                    if image[0, 0, 0] > image[0, 0, 2]:  # Heuristic for BGR detection
                        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                # If it's PIL Image, convert to numpy
                image = np.array(image)

            # Resize to model input size
            image = cv2.resize(image, (self.input_size, self.input_size))

            # Normalize pixel values
            image = image.astype(np.float32) / 255.0

            # Add batch dimension
            image = np.expand_dims(image, axis=0)

            return image

        except Exception as e:
            logger.error(f"Error preprocessing image: {e}")
            raise

    def predict(self, image_data):
        """
        Run prediction on the image
        """
        try:
            # Preprocess image
            processed_image = self.preprocess_image(image_data)

            # Make prediction
            predictions = self.model.predict(processed_image, verbose=0)[0]

            # Get top prediction
            top_index = np.argmax(predictions)
            top_confidence = float(predictions[top_index])

            # Prepare all class probabilities
            class_probabilities = []
            for i, (label, prob) in enumerate(zip(self.labels, predictions)):
                class_probabilities.append({
                    'class': label,
                    'probability': float(prob),
                    'index': i
                })

            return {
                'success': True,
                'predictions': class_probabilities,
                'top_prediction': {
                    'class': self.labels[top_index],
                    'probability': top_confidence,
                    'index': int(top_index)
                },
                'threshold_met': top_confidence >= self.confidence_threshold
            }

        except Exception as e:
            logger.error(f"Error making prediction: {e}")
            return {
                'success': False,
                'error': str(e)
            }


# Initialize classifier
# Replace these paths with your actual Teachable Machine exported model paths
MODEL_PATH = 'model/keras_model.h5'
LABELS_PATH = 'model/labels.txt'

try:
    classifier = TeachableMachineClassifier(MODEL_PATH, LABELS_PATH)
except Exception as e:
    logger.error(f"Failed to initialize classifier: {e}")
    classifier = None


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': classifier is not None,
        'labels': classifier.labels if classifier else None
    })


@app.route('/predict/image', methods=['POST'])
def predict_from_image():
    """
    Predict from uploaded image file
    Expects: multipart/form-data with 'image' file
    """
    if classifier is None:
        return jsonify({'error': 'Model not loaded'}), 500

    try:
        # Get image from request
        if 'image' not in request.files:
            return jsonify({'error': 'No image file provided'}), 400

        file = request.files['image']
        if file.filename == '':
            return jsonify({'error': 'Empty filename'}), 400

        # Read image file
        image_bytes = file.read()
        image = Image.open(io.BytesIO(image_bytes))
        image = np.array(image)

        # Make prediction
        result = classifier.predict(image)

        return jsonify(result)

    except Exception as e:
        logger.error(f"Error in predict_from_image: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/predict/base64', methods=['POST'])
def predict_from_base64():
    """
    Predict from base64 encoded image
    Expected JSON: {"image": "base64_string", "threshold": 0.5}
    """
    if classifier is None:
        return jsonify({'error': 'Model not loaded'}), 500

    try:
        data = request.get_json()
        if not data or 'image' not in data:
            return jsonify({'error': 'No image data provided'}), 400

        # Update threshold if provided
        if 'threshold' in data:
            classifier.confidence_threshold = float(data['threshold'])

        # Make prediction
        result = classifier.predict(data['image'])

        return jsonify(result)

    except Exception as e:
        logger.error(f"Error in predict_from_base64: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/predict/stream', methods=['POST'])
def predict_from_stream():
    """
    Predict from raw image bytes
    Expects: raw image bytes in request body (JPEG/PNG)
    """
    if classifier is None:
        return jsonify({'error': 'Model not loaded'}), 500

    try:
        # Read raw image bytes
        image_bytes = request.get_data()
        if not image_bytes:
            return jsonify({'error': 'No image data provided'}), 400

        # Convert to image
        image = Image.open(io.BytesIO(image_bytes))
        image = np.array(image)

        # Make prediction
        result = classifier.predict(image)

        return jsonify(result)

    except Exception as e:
        logger.error(f"Error in predict_from_stream: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    """
    Predict multiple images in one request
    Expected JSON: {"images": ["base64_string1", "base64_string2"]}
    """
    if classifier is None:
        return jsonify({'error': 'Model not loaded'}), 500

    try:
        data = request.get_json()
        if not data or 'images' not in data:
            return jsonify({'error': 'No images provided'}), 400

        results = []
        for idx, image_data in enumerate(data['images']):
            result = classifier.predict(image_data)
            result['index'] = idx
            results.append(result)

        return jsonify({
            'success': True,
            'batch_results': results,
            'total_processed': len(results)
        })

    except Exception as e:
        logger.error(f"Error in batch_predict: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/set_threshold', methods=['POST'])
def set_threshold():
    """Adjust confidence threshold"""
    if classifier is None:
        return jsonify({'error': 'Model not loaded'}), 500

    try:
        data = request.get_json()
        if not data or 'threshold' not in data:
            return jsonify({'error': 'Threshold value required'}), 400

        threshold = float(data['threshold'])
        if not 0 <= threshold <= 1:
            return jsonify({'error': 'Threshold must be between 0 and 1'}), 400

        classifier.confidence_threshold = threshold

        return jsonify({
            'success': True,
            'threshold': classifier.confidence_threshold
        })

    except Exception as e:
        logger.error(f"Error in set_threshold: {e}")
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    # Run the server
    app.run(host='0.0.0.0', port=5000, debug=True)