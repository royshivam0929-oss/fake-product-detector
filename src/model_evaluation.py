"""
Model evaluation utilities for the fake product detection system.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix, classification_report,
                             precision_recall_curve, auc)
import warnings
warnings.filterwarnings('ignore')


def evaluate_model(model, X_test, y_test, model_name="Model"):
    """
    Evaluate model performance on test set.
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test labels
        model_name (str): Name of the model
        
    Returns:
        dict: Dictionary of evaluation metrics
    """
    # Predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred, zero_division=0),
        'f1': f1_score(y_test, y_pred, zero_division=0),
        'roc_auc': roc_auc_score(y_test, y_pred_proba),
    }
    
    print(f"\n{'='*50}")
    print(f"Evaluation Results for {model_name}")
    print(f"{'='*50}")
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-Score:  {metrics['f1']:.4f}")
    print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")
    print(f"{'='*50}")
    
    return metrics, y_pred, y_pred_proba


def evaluate_multiple_models(models, X_test, y_test):
    """
    Evaluate multiple models and compare performance.
    
    Args:
        models (dict): Dictionary of trained models
        X_test: Test features
        y_test: Test labels
        
    Returns:
        dict: Dictionary of evaluation results for each model
    """
    results = {}
    predictions = {}
    
    for model_name, model in models.items():
        metrics, y_pred, y_pred_proba = evaluate_model(model, X_test, y_test, model_name)
        results[model_name] = metrics
        predictions[model_name] = {'pred': y_pred, 'proba': y_pred_proba}
    
    # Summary comparison
    print(f"\n{'='*70}")
    print("MODEL COMPARISON SUMMARY")
    print(f"{'='*70}")
    
    comparison_df = pd.DataFrame(results).round(4)
    print(comparison_df)
    print(f"{'='*70}")
    
    return results, predictions


def print_classification_report(y_test, y_pred, model_name="Model"):
    """
    Print detailed classification report.
    
    Args:
        y_test: Test labels
        y_pred: Predicted labels
        model_name (str): Name of the model
    """
    print(f"\nClassification Report for {model_name}:")
    print(classification_report(y_test, y_pred, target_names=['Genuine', 'Fake']))


def plot_confusion_matrix(y_test, y_pred, model_name="Model", ax=None):
    """
    Plot confusion matrix.
    
    Args:
        y_test: Test labels
        y_pred: Predicted labels
        model_name (str): Name of the model
        ax: Matplotlib axis
        
    Returns:
        np.ndarray: Confusion matrix
    """
    cm = confusion_matrix(y_test, y_pred)
    
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Genuine', 'Fake'],
                yticklabels=['Genuine', 'Fake'])
    ax.set_title(f'Confusion Matrix - {model_name}')
    ax.set_ylabel('True Label')
    ax.set_xlabel('Predicted Label')
    
    return cm


def plot_roc_curve(y_test, y_pred_proba, model_name="Model", ax=None):
    """
    Plot ROC curve.
    
    Args:
        y_test: Test labels
        y_pred_proba: Predicted probabilities
        model_name (str): Name of the model
        ax: Matplotlib axis
        
    Returns:
        tuple: (fpr, tpr, roc_auc)
    """
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    
    ax.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
    ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title(f'ROC Curve - {model_name}')
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    
    return fpr, tpr, roc_auc


def plot_precision_recall_curve(y_test, y_pred_proba, model_name="Model", ax=None):
    """
    Plot Precision-Recall curve.
    
    Args:
        y_test: Test labels
        y_pred_proba: Predicted probabilities
        model_name (str): Name of the model
        ax: Matplotlib axis
        
    Returns:
        tuple: (precision, recall, avg_precision)
    """
    precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
    avg_precision = auc(recall, precision)
    
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    
    ax.plot(recall, precision, color='blue', lw=2,
            label=f'Precision-Recall (AP = {avg_precision:.2f})')
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title(f'Precision-Recall Curve - {model_name}')
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    
    return precision, recall, avg_precision


def plot_metrics_comparison(results_dict, metrics_to_plot=None):
    """
    Plot metrics comparison across models.
    
    Args:
        results_dict (dict): Dictionary of evaluation results
        metrics_to_plot (list): Metrics to include in comparison
    """
    if metrics_to_plot is None:
        metrics_to_plot = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
    
    fig, axes = plt.subplots(1, len(metrics_to_plot), figsize=(15, 4))
    if len(metrics_to_plot) == 1:
        axes = [axes]
    
    for idx, metric in enumerate(metrics_to_plot):
        values = [results_dict[model][metric] for model in results_dict.keys()]
        axes[idx].bar(results_dict.keys(), values)
        axes[idx].set_title(f'{metric.upper()}')
        axes[idx].set_ylim([0, 1])
        axes[idx].set_ylabel('Score')
        plt.setp(axes[idx].xaxis.get_majorticklabels(), rotation=45)
        axes[idx].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    return fig


def generate_evaluation_report(models, X_test, y_test, y_test_original=None, save_path=None):
    """
    Generate comprehensive evaluation report.
    
    Args:
        models (dict): Dictionary of trained models
        X_test: Test features
        y_test: Test labels
        y_test_original: Original test labels (before encoding)
        save_path (str): Path to save the report
        
    Returns:
        dict: Complete evaluation results
    """
    results, predictions = evaluate_multiple_models(models, X_test, y_test)
    
    # Create detailed report
    report = {
        'summary_metrics': results,
        'detailed_results': {}
    }
    
    fig, axes = plt.subplots(len(models), 3, figsize=(15, 4*len(models)))
    if len(models) == 1:
        axes = axes.reshape(1, -1)
    
    for idx, (model_name, model) in enumerate(models.items()):
        y_pred = predictions[model_name]['pred']
        y_pred_proba = predictions[model_name]['proba']
        
        # Classification report
        report['detailed_results'][model_name] = {
            'classification_report': classification_report(y_test, y_pred, output_dict=True)
        }
        
        # Plots
        plot_confusion_matrix(y_test, y_pred, model_name, axes[idx, 0])
        plot_roc_curve(y_test, y_pred_proba, model_name, axes[idx, 1])
        plot_precision_recall_curve(y_test, y_pred_proba, model_name, axes[idx, 2])
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Evaluation report saved to {save_path}")
    
    return report, fig
