import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
import numpy as np
import cv2
import os
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt


class LetterDetectorCNN:
    def __init__(self, image_width=64, image_height=64, confidence_threshold=0.9):
        """
        Initialize the Letter Detector CNN

        Args:
            image_width: Width of input images
            image_height: Height of input images
            confidence_threshold: Minimum confidence for classification (0.0-1.0)
        """
        self.width = image_width
        self.height = image_height
        self.confidence_threshold = confidence_threshold
        self.classes = ['H', 'S', 'U']
        self.num_classes = len(self.classes)
        self.model = None

    def build_model(self):
        """Build the CNN architecture"""
        model = models.Sequential([
            # Input layer
            layers.Input(shape=(self.height, self.width, 1)),

            # First convolutional block
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            # Second convolutional block
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            # Third convolutional block
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.4),

            # Dense layers
            layers.Flatten(),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),

            # Output layer with softmax for probability distribution
            layers.Dense(self.num_classes, activation='softmax')
        ])

        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

        self.model = model
        return model

    def load_dataset_from_directory(self, dataset_dir):
        """
        Load dataset from directory structure:
        dataset_dir/
            H/
                H_0000.png
                H_0001.png
            S/
            U/
        """
        images = []
        labels = []

        for label_idx, letter in enumerate(self.classes):
            letter_dir = os.path.join(dataset_dir, letter)
            if not os.path.exists(letter_dir):
                print(f"Warning: Directory {letter_dir} does not exist")
                continue

            image_files = [f for f in os.listdir(letter_dir) if f.endswith('.png')]

            for img_file in image_files:
                img_path = os.path.join(letter_dir, img_file)
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

                if img is not None:
                    # Ensure correct size
                    if img.shape != (self.height, self.width):
                        img = cv2.resize(img, (self.width, self.height))

                    images.append(img)
                    labels.append(label_idx)

            print(f"Loaded {len(image_files)} images for '{letter}'")

        images = np.array(images)
        labels = np.array(labels)

        # Normalize to [0, 1]
        images = images.astype('float32') / 255.0

        # Add channel dimension
        images = np.expand_dims(images, axis=-1)

        return images, labels

    def load_dataset_from_arrays(self, images, labels):
        """Load dataset from numpy arrays"""
        # Normalize to [0, 1]
        images = images.astype('float32') / 255.0

        # Add channel dimension if needed
        if len(images.shape) == 3:
            images = np.expand_dims(images, axis=-1)

        return images, labels

    def train(self, X_train, y_train, X_val=None, y_val=None,
              epochs=50, batch_size=32, validation_split=0.2):
        """
        Train the model

        Args:
            X_train: Training images
            y_train: Training labels
            X_val: Validation images (optional)
            y_val: Validation labels (optional)
            epochs: Number of training epochs
            batch_size: Batch size
            validation_split: Validation split if X_val not provided
        """
        if self.model is None:
            self.build_model()

        # Data augmentation
        data_augmentation = keras.Sequential([
            layers.RandomRotation(0.2),
            layers.RandomZoom(0.1),
        ])

        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7
            )
        ]

        # Prepare validation data
        if X_val is None:
            validation_data = None
            validation_split_arg = validation_split
        else:
            validation_data = (X_val, y_val)
            validation_split_arg = 0.0

        # Train
        history = self.model.fit(
            X_train, y_train,
            batch_size=batch_size,
            epochs=epochs,
            validation_data=validation_data,
            validation_split=validation_split_arg,
            callbacks=callbacks,
            verbose=1
        )

        return history

    def predict(self, image, return_confidence=True):
        """
        Predict letter from image

        Args:
            image: Input image (HxW or HxWx1)
            return_confidence: Return confidence scores

        Returns:
            If return_confidence=True: (predicted_letter, confidence, all_probabilities)
            If return_confidence=False: predicted_letter
            If confidence < threshold: ('NONE', confidence, all_probabilities)
        """
        # Preprocess image
        if len(image.shape) == 2:
            image = np.expand_dims(image, axis=-1)

        if image.shape[:2] != (self.height, self.width):
            image = cv2.resize(image, (self.width, self.height))

        # Normalize
        if image.max() > 1.0:
            image = image.astype('float32') / 255.0

        # Add batch dimension
        image = np.expand_dims(image, axis=0)

        # Predict
        predictions = self.model.predict(image, verbose=0)[0]

        # Get predicted class and confidence
        predicted_idx = np.argmax(predictions)
        confidence = predictions[predicted_idx]

        # Check confidence threshold
        if confidence < self.confidence_threshold:
            predicted_letter = 'NONE'
        else:
            predicted_letter = self.classes[predicted_idx]

        if return_confidence:
            return predicted_letter, confidence, predictions
        else:
            return predicted_letter

    def predict_batch(self, images):
        """Predict multiple images at once"""
        results = []

        for img in images:
            result = self.predict(img, return_confidence=True)
            results.append(result)

        return results

    def evaluate(self, X_test, y_test):
        """Evaluate model on test set"""
        loss, accuracy = self.model.evaluate(X_test, y_test, verbose=0)

        # Get predictions
        predictions = self.model.predict(X_test, verbose=0)
        predicted_classes = np.argmax(predictions, axis=1)
        confidences = np.max(predictions, axis=1)

        # Count rejections (below threshold)
        rejections = np.sum(confidences < self.confidence_threshold)
        rejection_rate = rejections / len(X_test)

        print(f"\nEvaluation Results:")
        print(f"Loss: {loss:.4f}")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Rejection Rate: {rejection_rate:.2%} ({rejections}/{len(X_test)})")

        # Confusion matrix for non-rejected samples
        from sklearn.metrics import classification_report, confusion_matrix

        non_rejected_mask = confidences >= self.confidence_threshold
        if np.any(non_rejected_mask):
            y_test_filtered = y_test[non_rejected_mask]
            predicted_filtered = predicted_classes[non_rejected_mask]

            print("\nClassification Report (non-rejected samples):")
            print(classification_report(y_test_filtered, predicted_filtered,
                                        target_names=self.classes))

            print("\nConfusion Matrix:")
            cm = confusion_matrix(y_test_filtered, predicted_filtered)
            print(cm)

        return loss, accuracy

    def save_model(self, filepath):
        """Save model to file"""
        self.model.save(filepath)
        print(f"Model saved to {filepath}")

    def load_model(self, filepath):
        """Load model from file"""
        self.model = keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")

    def plot_training_history(self, history):
        """Plot training history"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

        # Plot accuracy
        ax1.plot(history.history['accuracy'], label='Train Accuracy')
        if 'val_accuracy' in history.history:
            ax1.plot(history.history['val_accuracy'], label='Val Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.set_title('Model Accuracy')
        ax1.legend()
        ax1.grid(True)

        # Plot loss
        ax2.plot(history.history['loss'], label='Train Loss')
        if 'val_loss' in history.history:
            ax2.plot(history.history['val_loss'], label='Val Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.set_title('Model Loss')
        ax2.legend()
        ax2.grid(True)

        plt.tight_layout()
        plt.savefig('training_history.png')
        print("Training history saved to training_history.png")
        plt.close()


# Example usage
if __name__ == "__main__":
    # Import the generator from previous script
    from letter_generator import LetterDataGenerator

    # Generate training data
    print("Generating training data...")
    generator = LetterDataGenerator(
        image_width=64,
        image_height=64,
        rotation_range=(0, 360),
        scale_x_range=(0.6, 1.4),
        scale_y_range=(0.6, 1.4),
        warp_strength=0.3
    )

    # Generate dataset
    images, labels = generator.generate_dataset(
        num_samples_per_letter=1000,
        output_dir='training_data'
    )

    # Split into train/val/test
    X_train, X_temp, y_train, y_temp = train_test_split(
        images, labels, test_size=0.3, random_state=42, stratify=labels
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )

    print(f"\nDataset split:")
    print(f"Train: {len(X_train)} samples")
    print(f"Val: {len(X_val)} samples")
    print(f"Test: {len(X_test)} samples")

    # Create and train model
    print("\nBuilding model...")
    detector = LetterDetectorCNN(
        image_width=64,
        image_height=64,
        confidence_threshold=0.9
    )

    detector.build_model()
    print(detector.model.summary())

    # Prepare data
    X_train_norm, y_train = detector.load_dataset_from_arrays(X_train, y_train)
    X_val_norm, y_val = detector.load_dataset_from_arrays(X_val, y_val)
    X_test_norm, y_test = detector.load_dataset_from_arrays(X_test, y_test)

    # Train
    print("\nTraining model...")
    history = detector.train(
        X_train_norm, y_train,
        X_val_norm, y_val,
        epochs=50,
        batch_size=32
    )

    # Plot training history
    detector.plot_training_history(history)

    # Evaluate
    print("\nEvaluating on test set...")
    detector.evaluate(X_test_norm, y_test)

    # Save model
    detector.save_model('letter_detector_model.keras')

    # Test prediction on a single image
    print("\nTesting prediction...")
    test_img = X_test[0]
    letter, confidence, probs = detector.predict(test_img)
    print(f"Predicted: {letter} (confidence: {confidence:.2%})")
    print(f"Probabilities - H: {probs[0]:.2%}, S: {probs[1]:.2%}, U: {probs[2]:.2%}")