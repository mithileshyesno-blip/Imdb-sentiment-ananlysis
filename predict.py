"""
Sentiment prediction demo script.
Shows how to use trained models to classify new reviews.
"""

import argparse
import os
from pathlib import Path
import numpy as np

from src.classifiers import (
    NaiveBayesClassifier,
    LogisticRegressionClassifier,
    SupportVectorClassifier,
    RandomForestSentimentClassifier,
)


class SentimentPredictor:
    """Load and use trained sentiment models for predictions."""

    def __init__(self, model_path: str, model_type: str = 'logistic_regression'):
        """
        Initialize predictor with a trained model.
        
        Args:
            model_path: Path to the saved model
            model_type: Type of model ('naive_bayes', 'logistic_regression', 'svm', 'random_forest')
        """
        self.model_type = model_type
        self.classifier = self._load_model(model_path, model_type)
        self.sentiment_labels = {0: 'NEGATIVE', 1: 'POSITIVE'}

    def _load_model(self, model_path: str, model_type: str):
        """Load a trained model from disk."""
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found at {model_path}")

        model_classes = {
            'naive_bayes': NaiveBayesClassifier,
            'logistic_regression': LogisticRegressionClassifier,
            'svm': SupportVectorClassifier,
            'random_forest': RandomForestSentimentClassifier,
        }

        if model_type not in model_classes:
            raise ValueError(f"Unknown model type: {model_type}")

        classifier = model_classes[model_type]()
        classifier.load(model_path)
        return classifier

    def predict(self, review: str) -> dict:
        """
        Predict sentiment for a single review.
        
        Args:
            review: Review text
            
        Returns:
            Dictionary with prediction and confidence
        """
        review_array = np.array([review])
        prediction = self.classifier.predict(review_array)[0]
        probabilities = self.classifier.predict_proba(review_array)[0]

        result = {
            'review': review,
            'sentiment': self.sentiment_labels[prediction],
            'sentiment_code': prediction,
            'confidence': float(probabilities[prediction]),
            'negative_score': float(probabilities[0]),
            'positive_score': float(probabilities[1]),
        }

        return result

    def predict_batch(self, reviews: list) -> list:
        """
        Predict sentiment for multiple reviews.
        
        Args:
            reviews: List of review texts
            
        Returns:
            List of predictions
        """
        predictions = self.classifier.predict(np.array(reviews))
        probabilities = self.classifier.predict_proba(np.array(reviews))

        results = []
        for review, pred, proba in zip(reviews, predictions, probabilities):
            result = {
                'review': review,
                'sentiment': self.sentiment_labels[pred],
                'sentiment_code': pred,
                'confidence': float(proba[pred]),
                'negative_score': float(proba[0]),
                'positive_score': float(proba[1]),
            }
            results.append(result)

        return results

    def print_prediction(self, result: dict) -> None:
        """Pretty print a prediction result."""
        print(f"\n{'='*70}")
        print(f"Review: {result['review'][:100]}..." if len(result['review']) > 100 else f"Review: {result['review']}")
        print(f"{'='*70}")
        print(f"Sentiment: {result['sentiment']}")
        print(f"Confidence: {result['confidence']:.2%}")
        print(f"Negative Score: {result['negative_score']:.4f}")
        print(f"Positive Score: {result['positive_score']:.4f}")
        print(f"{'='*70}")


def demo_predictions(model_dir: str = "models"):
    """Run demo predictions with sample reviews."""
    print("\n" + "="*70)
    print("SENTIMENT ANALYSIS PREDICTION DEMO")
    print("="*70)

    # Sample reviews for testing
    sample_reviews = [
        "This movie is absolutely amazing! Best film I've watched in years. The acting was brilliant and the plot kept me engaged throughout. Highly recommended!",
        "Terrible waste of time. The acting was awful, the plot made no sense, and I fell asleep halfway through. One of the worst movies ever made.",
        "It was okay, nothing special. Some good moments but overall forgettable. Not bad, just average.",
        "Fantastic cinematography and outstanding performances. A masterpiece of modern cinema!",
        "Horrible screenplay, terrible dialogue. I couldn't finish watching it. Extremely disappointed.",
    ]

    # Load default model (Logistic Regression)
    model_path = os.path.join(model_dir, "logistic_regression_model.pkl")

    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        print(f"Please run train.py first to generate models.")
        return

    print(f"\nLoading model from {model_path}...")
    predictor = SentimentPredictor(model_path, 'logistic_regression')

    print(f"\nMaking predictions on {len(sample_reviews)} sample reviews...\n")

    for i, review in enumerate(sample_reviews, 1):
        result = predictor.predict(review)
        print(f"\n[Sample {i}]")
        predictor.print_prediction(result)


def interactive_prediction(model_dir: str = "models", model_type: str = 'logistic_regression'):
    """Interactive sentiment prediction mode."""
    print("\n" + "="*70)
    print("INTERACTIVE SENTIMENT PREDICTION")
    print("="*70)

    model_path = os.path.join(model_dir, f"{model_type}_model.pkl")

    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        print(f"Available models: naive_bayes, logistic_regression, svm, random_forest")
        return

    print(f"\nLoading {model_type} model...")
    predictor = SentimentPredictor(model_path, model_type)

    print("\nEnter movie reviews to classify (type 'quit' to exit):")
    print("-" * 70)

    while True:
        user_input = input("\nEnter a review: ").strip()

        if user_input.lower() == 'quit':
            print("Exiting...")
            break

        if not user_input:
            print("Please enter a valid review.")
            continue

        result = predictor.predict(user_input)
        predictor.print_prediction(result)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Sentiment analysis prediction tool")
    parser.add_argument(
        '--mode',
        choices=['demo', 'interactive'],
        default='demo',
        help='Prediction mode',
    )
    parser.add_argument(
        '--model-dir',
        default='models',
        help='Directory containing saved models',
    )
    parser.add_argument(
        '--model-type',
        choices=['naive_bayes', 'logistic_regression', 'svm', 'random_forest'],
        default='logistic_regression',
        help='Model type to use',
    )

    args = parser.parse_args()

    if args.mode == 'demo':
        demo_predictions(args.model_dir)
    elif args.mode == 'interactive':
        interactive_prediction(args.model_dir, args.model_type)


if __name__ == "__main__":
    main()
