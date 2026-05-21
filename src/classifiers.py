"""
Sentiment classification models for IMDb reviews.
Implements multiple classification approaches.
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
import pickle
from typing import Optional, Tuple
from abc import ABC, abstractmethod


class SentimentClassifier(ABC):
    """Base class for sentiment classifiers."""

    @abstractmethod
    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """Train the classifier."""
        pass

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict sentiment."""
        pass

    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probability of each class."""
        pass

    @abstractmethod
    def save(self, filepath: str) -> None:
        """Save the model."""
        pass

    @abstractmethod
    def load(self, filepath: str) -> None:
        """Load the model."""
        pass


class NaiveBayesClassifier(SentimentClassifier):
    """Multinomial Naive Bayes classifier for sentiment analysis."""

    def __init__(self, max_features: int = 5000, ngram_range: Tuple = (1, 2)):
        """
        Initialize Naive Bayes classifier.
        
        Args:
            max_features: Maximum features for TF-IDF vectorizer
            ngram_range: N-gram range for vectorizer
        """
        self.vectorizer = TfidfVectorizer(
            max_features=max_features, ngram_range=ngram_range, stop_words='english'
        )
        self.model = MultinomialNB()
        self.is_trained = False

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """Train the classifier."""
        print("Training Naive Bayes classifier...")
        X_train_tfidf = self.vectorizer.fit_transform(X_train)
        self.model.fit(X_train_tfidf, y_train)
        self.is_trained = True
        print("Training complete.")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict sentiment labels."""
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction.")
        X_tfidf = self.vectorizer.transform(X)
        return self.model.predict(X_tfidf)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probability of each class."""
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction.")
        X_tfidf = self.vectorizer.transform(X)
        return self.model.predict_proba(X_tfidf)

    def save(self, filepath: str) -> None:
        """Save the model and vectorizer."""
        with open(filepath, 'wb') as f:
            pickle.dump({'vectorizer': self.vectorizer, 'model': self.model}, f)

    def load(self, filepath: str) -> None:
        """Load the model and vectorizer."""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            self.vectorizer = data['vectorizer']
            self.model = data['model']
            self.is_trained = True


class LogisticRegressionClassifier(SentimentClassifier):
    """Logistic Regression classifier for sentiment analysis."""

    def __init__(self, max_features: int = 5000, ngram_range: Tuple = (1, 2)):
        """
        Initialize Logistic Regression classifier.
        
        Args:
            max_features: Maximum features for TF-IDF vectorizer
            ngram_range: N-gram range for vectorizer
        """
        self.vectorizer = TfidfVectorizer(
            max_features=max_features, ngram_range=ngram_range, stop_words='english'
        )
        self.model = LogisticRegression(max_iter=1000, random_state=42)
        self.is_trained = False

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """Train the classifier."""
        print("Training Logistic Regression classifier...")
        X_train_tfidf = self.vectorizer.fit_transform(X_train)
        self.model.fit(X_train_tfidf, y_train)
        self.is_trained = True
        print("Training complete.")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict sentiment labels."""
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction.")
        X_tfidf = self.vectorizer.transform(X)
        return self.model.predict(X_tfidf)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probability of each class."""
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction.")
        X_tfidf = self.vectorizer.transform(X)
        return self.model.predict_proba(X_tfidf)

    def save(self, filepath: str) -> None:
        """Save the model and vectorizer."""
        with open(filepath, 'wb') as f:
            pickle.dump({'vectorizer': self.vectorizer, 'model': self.model}, f)

    def load(self, filepath: str) -> None:
        """Load the model and vectorizer."""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            self.vectorizer = data['vectorizer']
            self.model = data['model']
            self.is_trained = True


class SupportVectorClassifier(SentimentClassifier):
    """Support Vector Machine classifier for sentiment analysis."""

    def __init__(self, max_features: int = 5000, ngram_range: Tuple = (1, 2)):
        """
        Initialize SVM classifier.
        
        Args:
            max_features: Maximum features for TF-IDF vectorizer
            ngram_range: N-gram range for vectorizer
        """
        self.vectorizer = TfidfVectorizer(
            max_features=max_features, ngram_range=ngram_range, stop_words='english'
        )
        self.model = LinearSVC(random_state=42, max_iter=2000)
        self.is_trained = False

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """Train the classifier."""
        print("Training SVM classifier...")
        X_train_tfidf = self.vectorizer.fit_transform(X_train)
        self.model.fit(X_train_tfidf, y_train)
        self.is_trained = True
        print("Training complete.")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict sentiment labels."""
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction.")
        X_tfidf = self.vectorizer.transform(X)
        return self.model.predict(X_tfidf)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probability of each class."""
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction.")
        X_tfidf = self.vectorizer.transform(X)

        # Compute probabilities from decision function
        decision_function = self.model.decision_function(X_tfidf)
        proba = 1 / (1 + np.exp(-decision_function))
        return np.column_stack([1 - proba, proba])

    def save(self, filepath: str) -> None:
        """Save the model and vectorizer."""
        with open(filepath, 'wb') as f:
            pickle.dump({'vectorizer': self.vectorizer, 'model': self.model}, f)

    def load(self, filepath: str) -> None:
        """Load the model and vectorizer."""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            self.vectorizer = data['vectorizer']
            self.model = data['model']
            self.is_trained = True


class RandomForestSentimentClassifier(SentimentClassifier):
    """Random Forest classifier for sentiment analysis."""

    def __init__(self, max_features: int = 5000, ngram_range: Tuple = (1, 2)):
        """
        Initialize Random Forest classifier.
        
        Args:
            max_features: Maximum features for Count vectorizer
            ngram_range: N-gram range for vectorizer
        """
        self.vectorizer = CountVectorizer(
            max_features=max_features, ngram_range=ngram_range, stop_words='english'
        )
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.is_trained = False

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """Train the classifier."""
        print("Training Random Forest classifier...")
        X_train_counts = self.vectorizer.fit_transform(X_train).toarray()
        self.model.fit(X_train_counts, y_train)
        self.is_trained = True
        print("Training complete.")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict sentiment labels."""
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction.")
        X_counts = self.vectorizer.transform(X).toarray()
        return self.model.predict(X_counts)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probability of each class."""
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction.")
        X_counts = self.vectorizer.transform(X).toarray()
        return self.model.predict_proba(X_counts)

    def save(self, filepath: str) -> None:
        """Save the model and vectorizer."""
        with open(filepath, 'wb') as f:
            pickle.dump({'vectorizer': self.vectorizer, 'model': self.model}, f)

    def load(self, filepath: str) -> None:
        """Load the model and vectorizer."""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            self.vectorizer = data['vectorizer']
            self.model = data['model']
            self.is_trained = True
