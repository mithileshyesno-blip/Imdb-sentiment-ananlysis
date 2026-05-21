"""
Model evaluation and metrics for sentiment analysis.
Provides comprehensive performance assessment tools.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    auc,
    classification_report,
)
from typing import Dict, Tuple
import matplotlib.pyplot as plt
import seaborn as sns


class SentimentMetrics:
    """Calculate and report sentiment classification metrics."""

    @staticmethod
    def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
        """
        Calculate comprehensive metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            
        Returns:
            Dictionary of metrics
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred),
            'recall': recall_score(y_true, y_pred),
            'f1': f1_score(y_true, y_pred),
            'confusion_matrix': confusion_matrix(y_true, y_pred).tolist(),
        }

        return metrics

    @staticmethod
    def calculate_metrics_with_proba(
        y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray
    ) -> Dict:
        """
        Calculate metrics including ROC-AUC.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Predicted probabilities
            
        Returns:
            Dictionary of metrics including ROC-AUC
        """
        metrics = SentimentMetrics.calculate_metrics(y_true, y_pred)

        # Ensure y_proba is in correct format
        if y_proba.shape[1] == 2:
            proba_positive = y_proba[:, 1]
        else:
            proba_positive = y_proba

        metrics['roc_auc'] = roc_auc_score(y_true, proba_positive)

        return metrics

    @staticmethod
    def print_metrics(metrics: Dict, model_name: str = "Model") -> None:
        """
        Print metrics in a formatted manner.
        
        Args:
            metrics: Dictionary of metrics
            model_name: Name of the model
        """
        print(f"\n{'='*50}")
        print(f"{model_name} Performance Metrics")
        print(f"{'='*50}")
        print(f"Accuracy:  {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall:    {metrics['recall']:.4f}")
        print(f"F1-Score:  {metrics['f1']:.4f}")

        if 'roc_auc' in metrics:
            print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")

        print(f"\nConfusion Matrix:")
        cm = np.array(metrics['confusion_matrix'])
        print(f"  Predicted: 0    1")
        print(f"Actual 0:    {cm[0, 0]}     {cm[0, 1]}")
        print(f"Actual 1:    {cm[1, 0]}     {cm[1, 1]}")
        print(f"{'='*50}\n")

    @staticmethod
    def detailed_report(y_true: np.ndarray, y_pred: np.ndarray) -> str:
        """
        Generate detailed classification report.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            
        Returns:
            Classification report string
        """
        return classification_report(
            y_true, y_pred, target_names=['Negative', 'Positive']
        )

    @staticmethod
    def plot_confusion_matrix(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        title: str = "Confusion Matrix",
        save_path: str = None,
    ) -> None:
        """
        Plot confusion matrix.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            title: Plot title
            save_path: Path to save the figure
        """
        cm = confusion_matrix(y_true, y_pred)

        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=['Negative', 'Positive'],
            yticklabels=['Negative', 'Positive'],
        )
        plt.title(title)
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')

        if save_path:
            plt.savefig(save_path, dpi=100, bbox_inches='tight')
            print(f"Confusion matrix saved to {save_path}")

        plt.show()

    @staticmethod
    def plot_roc_curve(
        y_true: np.ndarray,
        y_proba: np.ndarray,
        title: str = "ROC Curve",
        save_path: str = None,
    ) -> None:
        """
        Plot ROC curve.
        
        Args:
            y_true: True labels
            y_proba: Predicted probabilities
            title: Plot title
            save_path: Path to save the figure
        """
        # Ensure y_proba is in correct format
        if y_proba.shape[1] == 2:
            proba_positive = y_proba[:, 1]
        else:
            proba_positive = y_proba

        fpr, tpr, thresholds = roc_curve(y_true, proba_positive)
        roc_auc = auc(fpr, tpr)

        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(title)
        plt.legend(loc="lower right")

        if save_path:
            plt.savefig(save_path, dpi=100, bbox_inches='tight')
            print(f"ROC curve saved to {save_path}")

        plt.show()

    @staticmethod
    def compare_models(
        models_metrics: Dict[str, Dict], save_path: str = None
    ) -> None:
        """
        Compare metrics across multiple models.
        
        Args:
            models_metrics: Dictionary with model names and their metrics
            save_path: Path to save the comparison figure
        """
        model_names = list(models_metrics.keys())
        accuracies = [models_metrics[m]['accuracy'] for m in model_names]
        precisions = [models_metrics[m]['precision'] for m in model_names]
        recalls = [models_metrics[m]['recall'] for m in model_names]
        f1_scores = [models_metrics[m]['f1'] for m in model_names]

        x = np.arange(len(model_names))
        width = 0.2

        fig, ax = plt.subplots(figsize=(12, 6))
        ax.bar(x - 1.5 * width, accuracies, width, label='Accuracy')
        ax.bar(x - 0.5 * width, precisions, width, label='Precision')
        ax.bar(x + 0.5 * width, recalls, width, label='Recall')
        ax.bar(x + 1.5 * width, f1_scores, width, label='F1-Score')

        ax.set_ylabel('Score')
        ax.set_title('Model Performance Comparison')
        ax.set_xticks(x)
        ax.set_xticklabels(model_names)
        ax.legend()
        ax.set_ylim([0, 1.0])

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=100, bbox_inches='tight')
            print(f"Comparison chart saved to {save_path}")

        plt.show()

    @staticmethod
    def plot_metrics_summary(
        models_metrics: Dict[str, Dict], save_path: str = None
    ) -> None:
        """
        Create a summary heatmap of metrics.
        
        Args:
            models_metrics: Dictionary with model names and their metrics
            save_path: Path to save the figure
        """
        model_names = list(models_metrics.keys())
        metrics_data = []

        for model_name in model_names:
            metrics = models_metrics[model_name]
            metrics_data.append([
                metrics['accuracy'],
                metrics['precision'],
                metrics['recall'],
                metrics['f1'],
                metrics.get('roc_auc', 0),
            ])

        metrics_array = np.array(metrics_data)

        plt.figure(figsize=(10, 6))
        sns.heatmap(
            metrics_array,
            annot=True,
            fmt='.4f',
            cmap='YlGn',
            xticklabels=['Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC'],
            yticklabels=model_names,
        )
        plt.title('Model Metrics Summary')

        if save_path:
            plt.savefig(save_path, dpi=100, bbox_inches='tight')
            print(f"Metrics summary saved to {save_path}")

        plt.show()
