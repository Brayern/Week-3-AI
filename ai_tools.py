# AI Tools and Applications - Practical Implementation
# Theme: "Mastering the AI Toolkit"
# Group Project Template (Scikit-learn, TensorFlow, spaCy)

# ================================================================
# TASK 1: Classical ML with Scikit-learn - Iris Species Classification
# ================================================================

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load dataset
iris = load_iris()
X = iris.data
y = iris.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train model
clf = DecisionTreeClassifier(random_state=42)
clf.fit(X_train, y_train)

# Predictions
y_pred = clf.predict(X_test)

# Evaluation
print("\n=== Task 1: Scikit-learn Decision Tree Results ===")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, average='macro'))
print("Recall:", recall_score(y_test, y_pred, average='macro'))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, cmap='Blues', fmt='g')
plt.title('Confusion Matrix - Iris Classification')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

# ================================================================
# TASK 2: Deep Learning with TensorFlow - MNIST Digit Classification
# ================================================================

import tensorflow as tf
from tensorflow.keras import layers, models

# Load dataset
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Normalize pixel values
x_train, x_test = x_train / 255.0, x_test / 255.0

# Reshape for CNN input
x_train = x_train[..., tf.newaxis]
x_test = x_test[..., tf.newaxis]

# Build CNN model
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax')
])

# Compile model
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# Train model
history = model.fit(x_train, y_train, epochs=5, validation_split=0.1, verbose=1)

# Evaluate
loss, acc = model.evaluate(x_test, y_test)
print(f"\n=== Task 2: TensorFlow CNN Results ===\nTest Accuracy: {acc:.4f}")

# Plot training history
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.legend()
plt.title('Training History - MNIST CNN')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.show()

# Display sample predictions
import numpy as np
predictions = model.predict(x_test[:5])
for i in range(5):
    plt.imshow(x_test[i].reshape(28,28), cmap='gray')
    plt.title(f"Predicted: {np.argmax(predictions[i])}, True: {y_test[i]}")
    plt.axis('off')
    plt.show()

# ================================================================
# TASK 3: NLP with spaCy - Named Entity Recognition & Sentiment
# ================================================================

import spacy

# Load spaCy English model
nlp = spacy.load("en_core_web_sm")

# Example text (Amazon product reviews)
text = """I recently bought the Apple iPhone 14 and the camera quality is fantastic! 
However, the battery life could be better. Samsung Galaxy S22 was also a good option."""

# Process text
doc = nlp(text)

print("\n=== Task 3: spaCy NER Results ===")
for ent in doc.ents:
    print(f"{ent.text} -> {ent.label_}")

# Simple rule-based sentiment analysis
positive_words = ["fantastic", "good", "great", "excellent", "amazing"]
negative_words = ["bad", "poor", "worse", "terrible", "disappointing"]

score = 0
for word in doc:
    if word.text.lower() in positive_words:
        score += 1
    elif word.text.lower() in negative_words:
        score -= 1

sentiment = "Positive" if score > 0 else "Negative" if score < 0 else "Neutral"
print(f"\nOverall Sentiment: {sentiment}")

# ================================================================
# END OF NOTEBOOK
# ================================================================

# Notes:
# - Add screenshots of outputs for your report.
# - Push this notebook to GitHub for submission.
# - Include ethical reflections and optimization notes in your final PDF report.