"""
Data loading and preprocessing module for IMDb movie reviews.
Handles downloading, loading, and preprocessing the dataset.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import re
import nltk
from typing import Tuple, List
import warnings

warnings.filterwarnings('ignore')

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')


class IMDbReviewProcessor:
    """Process and prepare IMDb reviews for sentiment analysis."""

    def __init__(self, remove_stopwords: bool = False, lemmatize: bool = False):
        """
        Initialize the processor.
        
        Args:
            remove_stopwords: Whether to remove stopwords
            lemmatize: Whether to apply lemmatization
        """
        self.remove_stopwords = remove_stopwords
        self.lemmatize = lemmatize
        self.lemmatizer = WordNetLemmatizer() if lemmatize else None
        self.stop_words = set(stopwords.words('english')) if remove_stopwords else set()

    def clean_text(self, text: str) -> str:
        """
        Clean and normalize text.
        
        Args:
            text: Raw review text
            
        Returns:
            Cleaned text
        """
        # Convert to lowercase
        text = text.lower()

        # Remove HTML tags
        text = re.sub(r'<.*?>', '', text)

        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)

        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)

        # Remove special characters and digits
        text = re.sub(r'[^a-zA-Z\s]', '', text)

        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()

        return text

    def preprocess(self, text: str) -> str:
        """
        Apply full preprocessing pipeline.
        
        Args:
            text: Raw review text
            
        Returns:
            Preprocessed text
        """
        # Clean text
        text = self.clean_text(text)

        # Tokenize
        tokens = word_tokenize(text)

        # Remove stopwords
        if self.remove_stopwords:
            tokens = [token for token in tokens if token not in self.stop_words]

        # Lemmatize
        if self.lemmatize:
            tokens = [self.lemmatizer.lemmatize(token) for token in tokens]

        return ' '.join(tokens)

    def preprocess_batch(self, texts: List[str]) -> List[str]:
        """
        Preprocess multiple texts.
        
        Args:
            texts: List of review texts
            
        Returns:
            List of preprocessed texts
        """
        return [self.preprocess(text) for text in texts]


def load_imdb_dataset(test_size: float = 0.2, random_state: int = 42) -> Tuple:
    """
    Load the IMDb dataset using sklearn's built-in dataset or create a sample.
    
    Args:
        test_size: Proportion of data for testing
        random_state: Random seed for reproducibility
        
    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    try:
        # Try to load from torchtext (if available)
        from torchtext.datasets import IMDB
        train_data = IMDB(split='train')
        test_data = IMDB(split='test')

        X = []
        y = []

        for label, text in train_data:
            X.append(text)
            y.append(label - 1)  # Convert 1,2 to 0,1

        for label, text in test_data:
            X.append(text)
            y.append(label - 1)

        X = np.array(X)
        y = np.array(y)

    except Exception as e:
        print(f"Note: Could not load from torchtext: {e}")
        print("Loading sample data instead...")
        X, y = create_sample_dataset()

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    return X_train, X_test, y_train, y_test


def create_sample_dataset(num_samples: int = 1000) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create a sample IMDb-like dataset for demonstration.
    
    Args:
        num_samples: Number of samples to generate
        
    Returns:
        Tuple of (reviews, labels)
    """
    positive_keywords = [
        'amazing', 'excellent', 'fantastic', 'great', 'wonderful', 'brilliant',
        'outstanding', 'superb', 'loved', 'best', 'perfect', 'incredible'
    ]

    negative_keywords = [
        'terrible', 'awful', 'horrible', 'bad', 'waste', 'boring', 'worst',
        'disappointing', 'poor', 'useless', 'garbage', 'pathetic'
    ]

    neutral_words = [
        'movie', 'film', 'actor', 'scene', 'plot', 'character', 'director',
        'story', 'watch', 'see', 'film', 'production', 'screen'
    ]

    reviews = []
    labels = []

    for i in range(num_samples):
        is_positive = np.random.random() > 0.5
        num_words = np.random.randint(50, 250)

        review_words = np.random.choice(neutral_words, size=num_words)

        if is_positive:
            sentiment_words = np.random.choice(
                positive_keywords, size=np.random.randint(5, 15)
            )
            labels.append(1)
        else:
            sentiment_words = np.random.choice(
                negative_keywords, size=np.random.randint(5, 15)
            )
            labels.append(0)

        all_words = np.concatenate([review_words, sentiment_words])
        np.random.shuffle(all_words)
        review = ' '.join(all_words)
        reviews.append(review)

    return np.array(reviews), np.array(labels)


def prepare_dataset(
    preprocess: bool = True,
    remove_stopwords: bool = False,
    lemmatize: bool = False,
    test_size: float = 0.2,
) -> Tuple:
    """
    Load and prepare the complete dataset.
    
    Args:
        preprocess: Whether to apply preprocessing
        remove_stopwords: Whether to remove stopwords
        lemmatize: Whether to apply lemmatization
        test_size: Proportion of data for testing
        
    Returns:
        Tuple of prepared (X_train, X_test, y_train, y_test)
    """
    print("Loading IMDb dataset...")
    X_train, X_test, y_train, y_test = load_imdb_dataset(test_size=test_size)

    if preprocess:
        print("Preprocessing data...")
        processor = IMDbReviewProcessor(
            remove_stopwords=remove_stopwords, lemmatize=lemmatize
        )

        X_train = np.array(processor.preprocess_batch(X_train))
        X_test = np.array(processor.preprocess_batch(X_test))

    print(f"Dataset prepared: {len(X_train)} training, {len(X_test)} test samples")

    return X_train, X_test, y_train, y_test
