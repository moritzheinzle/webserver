from tensorflowmodel import LetterDetectorCNN
from sklearn.model_selection import train_test_split

# 1. Create detector
detector = LetterDetectorCNN(
    image_width=64,
    image_height=64,
    confidence_threshold=0.9
)

# 2. Load data from your folder structure
print("Loading dataset from training_data folder...")
images, labels = detector.load_dataset_from_directory('training_data')

# 3. Split into train/validation/test sets
X_train, X_temp, y_train, y_temp = train_test_split(
    images, labels, test_size=0.3, random_state=42, stratify=labels
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)

print(f"Train: {len(X_train)} samples")
print(f"Val: {len(X_val)} samples")
print(f"Test: {len(X_test)} samples")

# 4. Build model
detector.build_model()
print(detector.model.summary())

# 5. Train the model
print("\nTraining model...")
history = detector.train(
    X_train, y_train,
    X_val, y_val,
    epochs=50,
    batch_size=32
)

# 6. Evaluate on test set
print("\nEvaluating model...")
detector.evaluate(X_test, y_test)

# 7. Save the trained model
detector.save_model('letter_detector_model.keras')
print("\nModel saved!")

# 8. Test prediction on a sample
print("\nTesting prediction on a sample image...")
test_img = X_test[0]
letter, confidence, probabilities = detector.predict(test_img)
print(f"Predicted: {letter} (confidence: {confidence:.2%})")
print(f"Probabilities - H: {probabilities[0]:.2%}, S: {probabilities[1]:.2%}, U: {probabilities[2]:.2%}")
