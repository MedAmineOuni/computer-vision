"""
Training pipeline for gesture classification CNN.
"""
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

# Configuration for LeapGestRecog dataset
DATA_DIR = "data/gestures"
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 15
MODEL_PATH = "models/gesture_classifier.h5"

GESTURE_CLASSES = [
    "palm", "l_shape", "fist", "fist_moved", "thumb",
    "index", "ok", "palm_moved", "c_shape", "down"
]

def create_model(num_classes):
    """CNN architecture for gesture classification."""
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(*IMG_SIZE, 3)),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    return model

def train():
    """Main training function."""
    # Data augmentation
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        validation_split=0.2
    )
    
    train_generator = train_datagen.flow_from_directory(
        DATA_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training',
        color_mode='rgb'
    )
    
    val_generator = train_datagen.flow_from_directory(
        DATA_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation',
        color_mode='rgb'
    )
    
    print(f"Classes found: {train_generator.class_indices}")
    
    # Create and compile model
    num_classes = len(train_generator.class_indices)
    model = create_model(num_classes)
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    model.summary()
    
    # Train
    history = model.fit(
        train_generator,
        epochs=EPOCHS,
        validation_data=val_generator
    )
    
    # Save model
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    model.save(MODEL_PATH)
    print(f"\nModel saved to {MODEL_PATH}")
    print(f"Final accuracy: {history.history['accuracy'][-1]:.2%}")
    print(f"Final val_accuracy: {history.history['val_accuracy'][-1]:.2%}")
    
    return history

if __name__ == "__main__":
    train()
