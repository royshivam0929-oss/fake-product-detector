"""
Utility functions for the fake product detection system.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json


def save_results_to_json(results, filepath):
    """
    Save evaluation results to JSON file.
    
    Args:
        results (dict): Results dictionary
        filepath (str): Path to save JSON
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert non-serializable objects
    results_copy = results.copy()
    for key, value in results_copy.items():
        if isinstance(value, dict):
            for subkey, subvalue in value.items():
                if isinstance(subvalue, (np.integer, np.floating)):
                    results_copy[key][subkey] = float(subvalue)
        elif isinstance(value, (np.integer, np.floating)):
            results_copy[key] = float(value)
    
    with open(filepath, 'w') as f:
        json.dump(results_copy, f, indent=2)
    
    print(f"Results saved to {filepath}")


def load_results_from_json(filepath):
    """
    Load evaluation results from JSON file.
    
    Args:
        filepath (str): Path to JSON file
        
    Returns:
        dict: Results dictionary
    """
    with open(filepath, 'r') as f:
        results = json.load(f)
    
    print(f"Results loaded from {filepath}")
    return results


def prepare_prediction_data(data_dict, scaler=None, encoders=None):
    """
    Prepare single prediction data point.
    
    Args:
        data_dict (dict): Dictionary with feature values
        scaler: Fitted scaler
        encoders (dict): Fitted encoders
        
    Returns:
        np.ndarray: Preprocessed features
    """
    from src.preprocessing import encode_categorical_features, normalize_numerical_features
    from config import CATEGORICAL_FEATURES, NUMERICAL_FEATURES
    
    # Convert to DataFrame
    df = pd.DataFrame([data_dict])
    
    # Encode categorical features
    if encoders:
        df, _ = encode_categorical_features(df, CATEGORICAL_FEATURES, encoders)
    
    # Normalize numerical features
    if scaler:
        df, _ = normalize_numerical_features(df, NUMERICAL_FEATURES, scaler)
    
    return df.values


def get_feature_statistics(df, target_column='is_fake'):
    """
    Get statistics for each feature by target class.
    
    Args:
        df (pd.DataFrame): Input dataframe
        target_column (str): Name of target column
        
    Returns:
        dict: Feature statistics by class
    """
    statistics = {}
    
    for column in df.columns:
        if column == target_column or df[column].dtype == 'object':
            continue
        
        genuine = df[df[target_column] == 0][column]
        fake = df[df[target_column] == 1][column]
        
        statistics[column] = {
            'genuine_mean': genuine.mean(),
            'genuine_std': genuine.std(),
            'fake_mean': fake.mean(),
            'fake_std': fake.std(),
            'difference': abs(genuine.mean() - fake.mean())
        }
    
    return statistics


def print_feature_statistics(statistics, top_n=10):
    """
    Print feature statistics sorted by difference.
    
    Args:
        statistics (dict): Feature statistics
        top_n (int): Number of top features to display
    """
    # Sort by difference
    sorted_stats = sorted(statistics.items(), 
                         key=lambda x: x[1]['difference'], 
                         reverse=True)
    
    print("\nTop Discriminative Features (Genuine vs Fake):")
    print(f"{'Feature':<30} {'Genuine Mean':<15} {'Fake Mean':<15} {'Difference':<15}")
    print("="*75)
    
    for feature, stats in sorted_stats[:top_n]:
        print(f"{feature:<30} {stats['genuine_mean']:<15.4f} "
              f"{stats['fake_mean']:<15.4f} {stats['difference']:<15.4f}")


def create_prediction_explanation(prediction, probability, feature_names, 
                                 model_feature_importance=None):
    """
    Create explanation for a prediction.
    
    Args:
        prediction (int): Predicted class (0 or 1)
        probability (float): Prediction probability
        feature_names (list): List of feature names
        model_feature_importance (dict): Feature importance from model
        
    Returns:
        dict: Explanation dictionary
    """
    label = "FAKE" if prediction == 1 else "GENUINE"
    confidence = probability if prediction == 1 else (1 - probability)
    
    explanation = {
        'prediction': label,
        'confidence': float(confidence),
        'probability_fake': float(probability),
        'probability_genuine': float(1 - probability),
        'recommendation': 'VERIFY' if confidence < 0.7 else 'CAUTION' if confidence > 0.85 else 'CHECK',
        'top_indicators': model_feature_importance if model_feature_importance else {}
    }
    
    return explanation


def validate_prediction_input(data_dict, required_features):
    """
    Validate prediction input data.
    
    Args:
        data_dict (dict): Input data dictionary
        required_features (list): Required feature names
        
    Returns:
        tuple: (is_valid, error_message)
    """
    missing_features = [f for f in required_features if f not in data_dict]
    
    if missing_features:
        return False, f"Missing required features: {missing_features}"
    
    # Check for NaN values
    for feature, value in data_dict.items():
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return False, f"Feature '{feature}' has invalid value"
    
    return True, "Input is valid"


def get_prediction_risk_level(probability, thresholds=None):
    """
    Determine risk level based on prediction probability.
    
    Args:
        probability (float): Prediction probability for fake class
        thresholds (dict): Risk level thresholds
        
    Returns:
        str: Risk level
    """
    if thresholds is None:
        thresholds = {
            'low': (0.0, 0.3),
            'medium': (0.3, 0.6),
            'high': (0.6, 0.8),
            'critical': (0.8, 1.0)
        }
    
    for level, (low, high) in thresholds.items():
        if low <= probability <= high:
            return level
    
    return "unknown"
