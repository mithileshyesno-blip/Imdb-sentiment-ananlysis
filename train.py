"""
Main training script for sentiment analysis.
Orchestrates data loading, model training, and evaluation.
"""

import argparse
import os
from pathlib import Path
import numpy as np
from datetime import datetime

from src.data_loader import prepare_dataset
from src.classifiers import (
    NaiveBayesClassifier,
    LogisticRegressionClassifier,
    SupportVectorClassifier,
    RandomForestSentimentClassifier,
)
from src.metrics import SentimentMetrics


def train_sentiment_models(
    model_types: list = None,
    preprocess: bool = True,
    remove_stopwords: bool = False,
    lemmatize: bool = False,
    test_size: float = 0.2,
    output_dir: str = "models",
) -> dict:
    """
    Train multiple sentiment analysis models.
    
    Args:
        model_types: List of model types to train
        preprocess: Whether to preprocess data
        remove_stopwords: Whether to remove stopwords
        lemmatize: Whether to apply lemmatization
        test_size: Proportion of data for testing
        output_dir: Directory to save models
        
    Returns:
        Dictionary containing trained models and their metrics
    """
    if model_types is None:
        model_types = ['naive_bayes', 'logistic_regression', 'svm', 'random_forest']

    # Create output directory
    Path(output_dir).mkdir(exist_ok=True)

    # Load and prepare data
    print("\n" + "="*60)
    print("SENTIMENT ANALYSIS TRAINING PIPELINE")
    print("="*60)

    X_train, X_test, y_train, y_test = prepare_dataset(
        preprocess=preprocess,
        remove_stopwords=remove_stopwords,
        lemmatize=lemmatize,
        test_size=test_size,
    )

    # Initialize models
    models = {}
    classifiers = {
        'naive_bayes': NaiveBayesClassifier(),
        'logistic_regression': LogisticRegressionClassifier(),
        'svm': SupportVectorClassifier(),
        'random_forest': RandomForestSentimentClassifier(),
    }

    results = {}

    # Train models
    print("\n" + "-"*60)
    print("TRAINING MODELS")
    print("-"*60)

    for model_type in model_types:
        if model_type not in classifiers:
            print(f"Warning: Unknown model type '{model_type}'. Skipping.")
            continue

        print(f"\n>>> Training {model_type.replace('_', ' ').title()}...")

        classifier = classifiers[model_type]
        classifier.train(X_train, y_train)

        # Make predictions
        y_pred = classifier.predict(X_test)
        y_proba = classifier.predict_proba(X_test)

        # Calculate metrics
        metrics = SentimentMetrics.calculate_metrics_with_proba(y_test, y_pred, y_proba)

        # Print results
        SentimentMetrics.print_metrics(metrics, model_type.replace('_', ' ').title())

        # Store results
        models[model_type] = classifier
        results[model_type] = {
            'model': classifier,
            'metrics': metrics,
            'y_pred': y_pred,
            'y_proba': y_proba,
        }

        # Save model
        model_path = os.path.join(output_dir, f"{model_type}_model.pkl")
        classifier.save(model_path)
        print(f"Model saved to {model_path}")

    # Model comparison
    print("\n" + "-"*60)
    print("MODEL COMPARISON")
    print("-"*60)

    models_metrics = {name: res['metrics'] for name, res in results.items()}

    # Print comparison table
    print("\nPerformance Summary:")
    print(f"{'Model':<25} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
    print("-" * 73)

    for model_name, metrics in sorted(
        models_metrics.items(), key=lambda x: x[1]['f1'], reverse=True
    ):
        print(
            f"{model_name:<25} {metrics['accuracy']:<12.4f} "
            f"{metrics['precision']:<12.4f} {metrics['recall']:<12.4f} "
            f"{metrics['f1']:<12.4f}"
        )

    # Find best model
    best_model = max(models_metrics.items(), key=lambda x: x[1]['f1'])
    print(f"\nBest Model: {best_model[0].replace('_', ' ').title()} (F1: {best_model[1]['f1']:.4f})")

    print("\n" + "="*60)

    return results, X_test, y_test


def main():
    """Main entry point for training."""
    parser = argparse.ArgumentParser(description="Train sentiment analysis models")
    parser.add_argument(
        '--models',
        nargs='+',
        default=['naive_bayes', 'logistic_regression', 'svm', 'random_forest'],
        choices=['naive_bayes', 'logistic_regression', 'svm', 'random_forest'],
        help='Models to train',
    )
    parser.add_argument(
        '--no-preprocess',
        action='store_true',
        help='Skip preprocessing',
    )
    parser.add_argument(
        '--remove-stopwords',
        action='store_true',
        help='Remove stopwords during preprocessing',
    )
    parser.add_argument(
        '--lemmatize',
        action='store_true',
        help='Apply lemmatization during preprocessing',
    )
    parser.add_argument(
        '--test-size',
        type=float,
        default=0.2,
        help='Test set size (default: 0.2)',
    )
    parser.add_argument(
        '--output-dir',
        default='models',
        help='Output directory for models',
    )

    args = parser.parse_args()

    # Train models
    results, X_test, y_test = train_sentiment_models(
        model_types=args.models,
        preprocess=not args.no_preprocess,
        remove_stopwords=args.remove_stopwords,
        lemmatize=args.lemmatize,
        test_size=args.test_size,
        output_dir=args.output_dir,
    )

    print("\nTraining completed successfully!")
    print(f"Results: {len(results)} models trained")
    print(f"Test set size: {len(y_test)} samples")


if __name__ == "__main__":
    main()
