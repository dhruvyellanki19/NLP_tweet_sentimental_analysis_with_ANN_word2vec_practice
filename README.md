# Twitter Sentiment Analysis using Deep Learning

## 📋 Project Overview

This project implements a comprehensive Twitter sentiment analysis system using deep learning techniques. The model classifies tweets as either positive or negative sentiment using natural language processing (NLP) techniques and an Artificial Neural Network (ANN).

## 🎯 Objectives

- Perform sentiment analysis on Twitter data
- Clean and preprocess text data using advanced NLP techniques
- Implement Word2Vec embeddings for feature extraction
- Build and train a deep neural network for binary classification
- Achieve high accuracy in sentiment prediction
- Visualize data insights through word clouds and performance metrics

## 📊 Dataset

The project uses a Twitter sentiment analysis dataset containing:
- **Format**: CSV file (`twitter_sentimental analysis.csv`)
- **Encoding**: Latin-1
- **Columns**: target, id, date, flag, user, text
- **Target Values**: 0 (negative sentiment), 4 (positive sentiment, converted to 1)
- **Size**: ~227MB (contains 1.6M tweets after duplicate removal and data cleaning)

**📥 Dataset Download:**
Due to GitHub's file size limitations, the dataset is not included in this repository. You can:
1. Download the Sentiment140 dataset from [Stanford's official source](http://help.sentiment140.com/for-students)
2. Or use any Twitter sentiment dataset with similar format
3. Place the CSV file in the project root as `twitter_sentimental analysis.csv`

## 🛠️ Technology Stack

### Libraries & Frameworks
- **Data Processing**: pandas, numpy
- **Visualization**: matplotlib, seaborn, wordcloud
- **NLP**: nltk, spacy, contractions, gensim
- **Machine Learning**: scikit-learn
- **Deep Learning**: TensorFlow/Keras
- **Text Processing**: regex (re)

```

## 🔄 Data Preprocessing Pipeline

### 1. Data Loading & Initial Cleaning
- Load CSV with proper encoding (latin-1)
- Extract relevant columns (target, text)
- Convert target labels (4 → 1 for positive sentiment)
- Remove duplicate entries

### 2. Text Preprocessing Steps
1. **Case Normalization**: Convert all text to lowercase
2. **URL & Mention Removal**: Remove HTTP links and @mentions using regex
3. **Special Character Cleaning**: Remove RT tags, hashtags, and special characters
4. **Tokenization**: Split text into individual tokens using NLTK
5. **Stopword Filtering**: Remove common English stopwords while preserving sentiment-critical words
6. **Contraction Expansion**: Expand contractions (can't → cannot, won't → will not)
7. **Lemmatization**: Reduce words to their root forms using WordNetLemmatizer
8. **Junk Token Removal**: Remove HTML entities and meaningless tokens

### 3. Feature Engineering
- **Word Count Analysis**: Calculate word count per tweet for statistical insights
- **Word2Vec Embeddings**: Train custom Word2Vec model with 100-dimensional vectors
- **Tweet Vectorization**: Convert preprocessed tweets to numerical vectors
- **Data Standardization**: Apply StandardScaler to normalize features

## 🏗️ Model Architecture

### Deep Neural Network Structure
```
Input Layer:     128 neurons (input_dim=100)
                ↓ (LeakyReLU activation)
                ↓ (Batch Normalization)

Hidden Layer 1:  128 neurons (LeakyReLU)
                ↓ (Batch Normalization)

Hidden Layer 2:  128 neurons (LeakyReLU)
                ↓ (Batch Normalization)
                ↓ (Dropout 0.3)

Hidden Layer 3:  64 neurons (LeakyReLU)
                ↓ (Batch Normalization)
                ↓ (Dropout 0.3)

Output Layer:    1 neuron (Sigmoid activation)
```

### Model Configuration
- **Optimizer**: Adam (learning_rate=0.001)
- **Loss Function**: Binary Crossentropy
- **Metrics**: Accuracy
- **Regularization**: Dropout (0.3), Batch Normalization
- **Early Stopping**: Monitor val_loss, patience=5

## 📈 Training Process

### Data Split
- **Training Set**: 80% of data
- **Test Set**: 20% of data
- **Validation Split**: 20% of training data (during training)
- **Stratification**: Maintains class distribution across splits

### Training Configuration
- **Epochs**: Up to 100 (with early stopping)
- **Batch Size**: 32
- **Validation**: 20% of training data
- **Callbacks**: Early stopping to prevent overfitting

## 📊 Evaluation Metrics

### Performance Indicators
- **Accuracy Score**: Overall prediction accuracy
- **Confusion Matrix**: Detailed classification results
- **Training/Validation Curves**: Monitor overfitting and convergence

### Visualization Components
- **Word Clouds**: Separate visualizations for positive and negative sentiments
- **Training History**: Accuracy and loss curves over epochs
- **Word Count Distribution**: Statistical analysis of tweet lengths
- **Class Distribution**: Balance analysis of sentiment classes

## 📁 Project Structure

```
twitter-sentimental-analysis/
├── tweet_sentimental_analysis.ipynb    # Main Jupyter notebook
├── twitter_sentimental analysis.csv    # Dataset file
├── requirements.txt                    # Python dependencies
├── tweet_sentiment_venv/              # Virtual environment
└── README.md                          # Project documentation
```

## 🚀 Setup & Installation

### 1. Environment Setup
```bash
# Create virtual environment
python3 -m venv tweet_sentiment_venv

# Activate virtual environment
source tweet_sentiment_venv/bin/activate  # macOS/Linux
# OR
tweet_sentiment_venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt
```

### 2. NLTK Data Download
```python
import nltk
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('wordnet')
```

### 3. SpaCy Model Download
```bash
python -m spacy download en_core_web_sm
```

## 💡 Key Features

### Advanced NLP Techniques
- **Custom Stopword Filtering**: Preserves sentiment-important negation words
- **Contraction Handling**: Proper expansion of informal text
- **Lemmatization**: Reduces vocabulary while preserving meaning
- **Word2Vec Embeddings**: Captures semantic relationships between words

### Robust Model Design
- **Batch Normalization**: Improves training stability
- **Dropout Regularization**: Prevents overfitting
- **Early Stopping**: Optimal training duration
- **LeakyReLU Activation**: Addresses vanishing gradient problem

### Comprehensive Analysis
- **Sentiment-Specific Word Clouds**: Visual insights into class-specific vocabulary
- **Statistical Analysis**: Word count distributions and class balance
- **Performance Visualization**: Training curves and evaluation metrics

## 🔍 Usage Examples

### Running the Analysis
1. Open the Jupyter notebook: `tweet_sentimental_analysis.ipynb`
2. Execute cells sequentially to:
   - Load and preprocess data
   - Train Word2Vec embeddings
   - Build and train the neural network
   - Evaluate model performance
   - Generate visualizations

### Making Predictions
```python
# Preprocess new text
new_text = "I love this product!"
processed_text = preprocess_pipeline(new_text)

# Convert to vector
vector = get_tweet_vector(processed_text.split(), model, 100)
vector = sc.transform([vector])

# Predict sentiment
prediction = model.predict(vector)
sentiment = "Positive" if prediction > 0.5 else "Negative"
```

## 📊 Expected Results

- **Model Accuracy**: Typically achieves 75-85% accuracy on test data
- **Training Time**: Varies based on dataset size and hardware
- **Word2Vec Quality**: Captures semantic similarity (e.g., "love" similar to "like", "enjoy")

## 🔧 Troubleshooting

### Common Issues
1. **TensorFlow Compatibility**: Ensure TensorFlow 2.15.0 with numpy 1.24.3
2. **Memory Issues**: Reduce batch size or use smaller dataset subset
3. **NLTK Downloads**: Ensure all required NLTK data is downloaded
4. **Encoding Errors**: Use latin-1 encoding for dataset loading

### Performance Optimization
- **GPU Utilization**: Use GPU-enabled TensorFlow for faster training
- **Batch Size Tuning**: Adjust based on available memory
- **Vector Dimensions**: Experiment with different Word2Vec dimensions

## 🤝 Contributing

Contributions are welcome! Areas for improvement:
- Hyperparameter optimization
- Additional preprocessing techniques
- Alternative neural network architectures
- Performance benchmarking
- Extended evaluation metrics

## 📝 License

This project is open source and available under the [MIT License](LICENSE).

## 🙏 Acknowledgments

- Twitter dataset for sentiment analysis research
- NLTK and SpaCy communities for NLP tools
- TensorFlow team for deep learning framework
- Gensim developers for Word2Vec implementation

