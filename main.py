"""
Computer Vision Mini-Project Demo
"""
import cv2
from core.hand_tracker import HandGestureClassifier

def main():
    classifier = HandGestureClassifier(model_path="models/gesture_classifier.h5")
    cap = cv2.VideoCapture(0)
    
    print("Hand Gesture Classification - Computer Vision Component")
    print(f"Possible classes: {classifier.get_classes()}")
    print("Press 'q' to quit")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        result = classifier.predict(frame)
        
        label = f"Class: {result['class']} ({result['confidence']:.2f})"
        cv2.putText(frame, label, (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        cv2.imshow('Gesture Classification', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
