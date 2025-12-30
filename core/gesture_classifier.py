"""
CNN-based gesture classifier (no MediaPipe dependency).
"""
import cv2
import numpy as np
import tensorflow as tf

class GestureClassifier:
    """
    Computer Vision component for hand gesture classification.
    Input: Image (BGR format)
    Output: Predicted class/label
    """
    
    GESTURE_CLASSES = [
        "c_shape", "down", "fist", "fist_moved", "index",
        "l_shape", "ok", "palm", "palm_moved", "thumb"
    ]
    
    def __init__(self, model_path="models/gesture_classifier.h5"):
        self.model = tf.keras.models.load_model(model_path)
        self.img_size = (128, 128)
    
    def predict(self, image):
        """
        Classify gesture in image.
        Args:
            image: Input image (BGR format)
        Returns:
            dict with 'class' and 'confidence'
        """
        # Preprocess
        img = cv2.resize(image, self.img_size)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img / 255.0
        img = np.expand_dims(img, axis=0)
        
        # Predict
        predictions = self.model.predict(img, verbose=0)
        class_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][class_idx])
        
        return {
            'class': self.GESTURE_CLASSES[class_idx],
            'confidence': confidence
        }
    
    def get_classes(self):
        return self.GESTURE_CLASSES
