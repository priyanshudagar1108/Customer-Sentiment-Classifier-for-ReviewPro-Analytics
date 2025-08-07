import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from .data_preprocessing import TextPreprocessor
from .model import SentimentClassifier
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

def load_and_prepare_data(file_path, text_column, label_column):
    """
    Load and prepare the data for training
    """
    # Load data
    df = pd.read_csv(file_path)
    
    # Preprocess text
    preprocessor = TextPreprocessor()
    df = preprocessor.prepare_data(df, text_column)
    
    # Encode labels
    le = LabelEncoder()
    labels = le.fit_transform(df[label_column])
    
    # Convert to one-hot encoding
    labels = tf.keras.utils.to_categorical(labels)
    
    return df['processed_text'].values, labels, le

def plot_training_history(history):
    """
    Plot training history
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Plot accuracy
    ax1.plot(history.history['accuracy'], label='Training Accuracy')
    ax1.plot(history.history['val_accuracy'], label='Validation Accuracy')
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    
    # Plot loss
    ax2.plot(history.history['loss'], label='Training Loss')
    ax2.plot(history.history['val_loss'], label='Validation Loss')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    
    plt.tight_layout()
    plt.show()

def main():
    # Set the path to our sample dataset
    import os
    file_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "reviews.csv")
    text_column = "review_text"
    label_column = "sentiment"
    
    # Load and prepare data
    texts, labels, label_encoder = load_and_prepare_data(file_path, text_column, label_column)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42
    )
    
    # Create and train model
    classifier = SentimentClassifier()
    
    # Prepare sequences
    X_train_seq = classifier.prepare_sequences(X_train, fit=True)
    X_test_seq = classifier.prepare_sequences(X_test)
    
    # Create and train model
    model = classifier.create_model(num_classes=3)
    history = classifier.train(X_train_seq, y_train, X_test_seq, y_test)
    
    # Plot training history
    plot_training_history(history)

if __name__ == "__main__":
    main()
