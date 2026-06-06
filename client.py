import requests
import cv2
import base64
import time
from PIL import ImageGrab
import numpy as np


class WebcamStreamClient:
    def __init__(self, server_url='http://localhost:5000'):
        self.server_url = server_url

    def send_image_file(self, image_path):
        """Send an image file to the server"""
        with open(image_path, 'rb') as f:
            files = {'image': f}
            response = requests.post(f'{self.server_url}/predict/image', files=files)
        return response.json()

    def send_base64_image(self, image_array):
        """Send base64 encoded image to the server"""
        _, buffer = cv2.imencode('.jpg', image_array)
        image_base64 = base64.b64encode(buffer).decode('utf-8')

        data = {'image': image_base64}
        response = requests.post(f'{self.server_url}/predict/base64', json=data)
        return response.json()

    def send_raw_bytes(self, image_array):
        """Send raw image bytes to the server"""
        _, buffer = cv2.imencode('.jpg', image_array)
        response = requests.post(f'{self.server_url}/predict/stream', data=buffer.tobytes())
        return response.json()

    def stream_webcam(self, camera_id=0, interval=1.0):
        """Stream webcam frames to server"""
        cap = cv2.VideoCapture(camera_id)

        print("Starting webcam stream. Press 'q' to quit.")

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                # Send frame to server
                result = self.send_raw_bytes(frame)

                if result.get('success'):
                    top_pred = result['top_prediction']
                    print(f"\nPrediction: {top_pred['class']}")
                    print(f"Confidence: {top_pred['probability']:.3f}")
                    print(f"Threshold met: {result['threshold_met']}")

                    # Display all probabilities
                    print("\nAll probabilities:")
                    for pred in result['predictions']:
                        print(f"  {pred['class']}: {pred['probability']:.3f}")
                else:
                    print(f"Error: {result.get('error')}")

                # Show webcam feed
                cv2.imshow('Webcam', frame)

                # Wait interval or quit
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

                time.sleep(interval)

        finally:
            cap.release()
            cv2.destroyAllWindows()

    def test_server_health(self):
        """Check if server is running and model is loaded"""
        response = requests.get(f'{self.server_url}/health')
        return response.json()

    def set_confidence_threshold(self, threshold):
        """Adjust confidence threshold"""
        data = {'threshold': threshold}
        response = requests.post(f'{self.server_url}/set_threshold', json=data)
        return response.json()


# Example usage
if __name__ == '__main__':
    client = WebcamStreamClient()

    # Check server health
    print("Checking server health...")
    health = client.test_server_health()
    print(f"Server status: {health}")

    # Example: Stream webcam
    client.stream_webcam(interval=0.5)  # Send frame every 0.5 seconds

    # Or send a single image
    # result = client.send_image_file('test_image.jpg')
    # print(result)