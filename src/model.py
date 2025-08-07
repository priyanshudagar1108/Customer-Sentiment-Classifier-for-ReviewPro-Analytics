import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Embedding, LSTM
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import numpy as np

class SentimentClassifier:
    def __init__(self, max_words=10000, max_len=200, embedding_dim=100):
        self.max_words = max_words
        self.max_len = max_len
        self.embedding_dim = embedding_dim
        self.tokenizer = Tokenizer(num_words=max_words)
        self.model = None

    def create_model(self, num_classes=3):
        """
        Create an ANN model for sentiment classification
        """
        model = Sequential([
            Embedding(self.max_words, self.embedding_dim, input_length=self.max_len),
            LSTM(128, return_sequences=True),
            LSTM(64),
            Dense(64, activation='relu'),
            Dropout(0.5),
            Dense(num_classes, activation='softmax')
        ])
        
        model.compile(optimizer='adam',
                     loss='categorical_crossentropy',
                     metrics=['accuracy'])
        
        self.model = model
        return model

    def prepare_sequences(self, texts, fit=False):
        """
        Convert text to sequences and pad them
        """
        if fit:
            self.tokenizer.fit_on_texts(texts)
        
        sequences = self.tokenizer.texts_to_sequences(texts)
        return pad_sequences(sequences, maxlen=self.max_len)

    def train(self, X_train, y_train, X_val, y_val, epochs=10, batch_size=32):
        """
        Train the model
        """
        if self.model is None:
            raise ValueError("Model not created. Call create_model first.")
        
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size
        )
        
        return history

    def predict(self, texts):
        """
        Predict sentiment for new texts
        """
        sequences = self.prepare_sequences(texts, fit=False)
        predictions = self.model.predict(sequences)
        return predictions
