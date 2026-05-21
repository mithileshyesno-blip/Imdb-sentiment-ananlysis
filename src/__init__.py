"""
IMDb Movie Reviews Sentiment Analysis System
A comprehensive sentiment analysis framework for classifying movie reviews as positive or negative.
"""

__version__ = "1.0.0"
__author__ = "AI Assistant"

from src.data_loader import (
    IMDbReviewProcessor,
    load_imdb_dataset,
    prepare_dataset,
)
from src.classifiers import (
    NaiveBayesClassifier,
    LogisticRegressionClassifier,
    SupportVectorClassifier,
    RandomForestSentimentClassifier,
)
from src.metrics import SentimentMetrics

__all__ = [
    'IMDbReviewProcessor',
    'load_imdb_dataset',
    'prepare_dataset',
    'NaiveBayesClassifier',
    'LogisticRegressionClassifier',
    'SupportVectorClassifier',
    'RandomForestSentimentClassifier',
    'SentimentMetrics',
]
