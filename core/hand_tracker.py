"""
CNN-based gesture classifier (no MediaPipe dependency).
"""
import cv2
import numpy as np
import os

class HandGestureClassifier:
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
        self.img_size = (128, 128)
        self.model = None
        
        if model_path and os.path.exists(model_path):
            import tensorflow as tf
            self.model = tf.keras.models.load_model(model_path)
            print(f"Loaded model from {model_path}")
        else:
            print("No model found. Using demo mode (random predictions).")
    
    def predict(self, image):
        """
        Classify gesture in image.
        """
        if self.model is None:
            # Demo mode - random prediction
            idx = np.random.randint(0, len(self.GESTURE_CLASSES))
            return {
                'class': self.GESTURE_CLASSES[idx],
                'confidence': 0.5
            }
        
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


# Backward compatibility alias
HandTracker = HandGestureClassifier
