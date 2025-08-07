# ReviewPro Analytics - Customer Sentiment Analysis

This project implements a deep learning model for classifying customer reviews into positive, neutral, and negative sentiments using Natural Language Processing (NLP) techniques.

## Project Structure
```
CustomerSentimentClass/
├── src/
│   ├── data_preprocessing.py
│   ├── model.py
│   └── main.py
├── requirements.txt
└── README.md
```

## Setup

1. Create a virtual environment:
```bash
python -m venv .venv
```

2. Activate the virtual environment:
- Windows:
```bash
.venv\Scripts\activate
```
- Linux/Mac:
```bash
source .venv/bin/activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Features

- Text preprocessing using NLTK
  - Tokenization
  - Stopword removal
  - Lemmatization
- Deep Learning model using TensorFlow/Keras
  - LSTM layers for sequence processing
  - Dense layers for classification
- Support for multiclass classification (positive, neutral, negative)
- Training history visualization

## Usage

1. Prepare your dataset in CSV format with at least two columns:
   - Text column containing the reviews
   - Label column containing the sentiment (positive, neutral, negative)

2. Update the `main.py` file with your dataset path and column names:
```python
file_path = "path_to_your_data.csv"
text_column = "review_text"
label_column = "sentiment"
```

3. Run the training script:
```bash
python src/main.py
```

## Model Architecture

The sentiment classification model uses:
- Word embeddings
- Bidirectional LSTM layers
- Dense layers with dropout for regularization
- Softmax activation for multi-class classification

## Requirements

- Python 3.6+
- TensorFlow 2.6.0+
- NLTK 3.6.3+
- scikit-learn
- pandas
- numpy
- matplotlib
- seaborn
