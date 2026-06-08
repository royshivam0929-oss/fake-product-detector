"""
Model training utilities for the fake product detection system.
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_validate, GridSearchCV
from xgboost import XGBClassifier
import warnings
warnings.filterwarnings('ignore')

from config import MODEL_CONFIG, MODELS_DIR, CV_FOLDS, RANDOM_SEED


def train_logistic_regression(X_train, y_train, params=None):
    """
    Train logistic regression model.
    
    Args:
        X_train: Training features
        y_train: Training labels
        params (dict): Model parameters
        
    Returns:
        LogisticRegression: Trained model
    """
    if params is None:
        params = MODEL_CONFIG['logistic_regression']
    
    model = LogisticRegression(**params)
    model.fit(X_train, y_train)
    print("Logistic Regression model trained successfully!")
    return model


def train_random_forest(X_train, y_train, params=None):
    """
    Train random forest model.
    
    Args:
        X_train: Training features
        y_train: Training labels
        params (dict): Model parameters
        
    Returns:
        RandomForestClassifier: Trained model
    """
    if params is None:
        params = MODEL_CONFIG['random_forest']
    
    model = RandomForestClassifier(**params)
    model.fit(X_train, y_train)
    print("Random Forest model trained successfully!")
    return model


def train_xgboost(X_train, y_train, params=None):
    """
    Train XGBoost model.
    
    Args:
        X_train: Training features
        y_train: Training labels
        params (dict): Model parameters
        
    Returns:
        XGBClassifier: Trained model
    """
    if params is None:
        params = MODEL_CONFIG['xgboost']
    
    model = XGBClassifier(**params, use_label_encoder=False, eval_metric='logloss')
    model.fit(X_train, y_train)
    print("XGBoost model trained successfully!")
    return model


def train_models(X_train, y_train, models_to_train=['logistic_regression', 'random_forest', 'xgboost']):
    """
    Train multiple models.
    
    Args:
        X_train: Training features
        y_train: Training labels
        models_to_train (list): List of model names to train
        
    Returns:
        dict: Dictionary of trained models
    """
    trained_models = {}
    
    if 'logistic_regression' in models_to_train:
        trained_models['logistic_regression'] = train_logistic_regression(X_train, y_train)
    
    if 'random_forest' in models_to_train:
        trained_models['random_forest'] = train_random_forest(X_train, y_train)
    
    if 'xgboost' in models_to_train:
        trained_models['xgboost'] = train_xgboost(X_train, y_train)
    
    print(f"\nTrained {len(trained_models)} models successfully!")
    return trained_models


def cross_validate_model(model, X, y, cv=CV_FOLDS, scoring=None):
    """
    Perform cross-validation on a model.
    
    Args:
        model: Model to validate
        X: Features
        y: Labels
        cv (int): Number of folds
        scoring (list): Scoring metrics
        
    Returns:
        dict: Cross-validation results
    """
    if scoring is None:
        scoring = ['accuracy', 'precision', 'recall', 'f1']
    
    cv_results = cross_validate(model, X, y, cv=cv, scoring=scoring, return_train_score=True)
    
    print(f"\nCross-Validation Results (CV={cv}):")
    for metric in scoring:
        test_scores = cv_results[f'test_{metric}']
        train_scores = cv_results[f'train_{metric}']
        print(f"  {metric.upper()}:")
        print(f"    Test:  {test_scores.mean():.4f} (+/- {test_scores.std():.4f})")
        print(f"    Train: {train_scores.mean():.4f} (+/- {train_scores.std():.4f})")
    
    return cv_results


def hyperparameter_tuning(X_train, y_train, model_name='random_forest', 
                         param_grid=None, cv=CV_FOLDS):
    """
    Perform grid search for hyperparameter tuning.
    
    Args:
        X_train: Training features
        y_train: Training labels
        model_name (str): Name of the model
        param_grid (dict): Parameter grid for GridSearchCV
        cv (int): Number of folds
        
    Returns:
        GridSearchCV: Fitted grid search object
    """
    if model_name == 'random_forest':
        model = RandomForestClassifier(random_state=RANDOM_SEED)
        if param_grid is None:
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [10, 15, 20],
                'min_samples_split': [2, 5, 10],
            }
    elif model_name == 'xgboost':
        model = XGBClassifier(random_state=RANDOM_SEED, use_label_encoder=False)
        if param_grid is None:
            param_grid = {
                'n_estimators': [50, 100, 150],
                'max_depth': [5, 7, 9],
                'learning_rate': [0.05, 0.1, 0.15],
            }
    else:
        print(f"Model {model_name} not supported for hyperparameter tuning")
        return None
    
    print(f"Starting hyperparameter tuning for {model_name}...")
    grid_search = GridSearchCV(model, param_grid, cv=cv, n_jobs=-1, verbose=1)
    grid_search.fit(X_train, y_train)
    
    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best CV score: {grid_search.best_score_:.4f}")
    
    return grid_search


def save_model(model, model_name, filepath=None):
    """
    Save trained model to disk.
    
    Args:
        model: Trained model
        model_name (str): Name of the model
        filepath (str): Path to save the model
        
    Returns:
        str: Path where model was saved
    """
    if filepath is None:
        filepath = MODELS_DIR / f"{model_name}_model.joblib"
    
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    joblib.dump(model, filepath)
    print(f"Model saved to {filepath}")
    return str(filepath)


def load_model(filepath):
    """
    Load trained model from disk.
    
    Args:
        filepath (str): Path to the saved model
        
    Returns:
        Trained model
    """
    model = joblib.load(filepath)
    print(f"Model loaded from {filepath}")
    return model


def save_preprocessing_artifacts(scaler, encoders, filepath_prefix=None):
    """
    Save preprocessing artifacts (scaler and encoders).
    
    Args:
        scaler: Fitted scaler
        encoders (dict): Fitted encoders
        filepath_prefix (str): Prefix for filepath
        
    Returns:
        tuple: (scaler_path, encoders_path)
    """
    if filepath_prefix is None:
        filepath_prefix = MODELS_DIR / "preprocessing"
    
    filepath_prefix = Path(filepath_prefix)
    filepath_prefix.parent.mkdir(parents=True, exist_ok=True)
    
    scaler_path = filepath_prefix.parent / f"{filepath_prefix.name}_scaler.joblib"
    encoders_path = filepath_prefix.parent / f"{filepath_prefix.name}_encoders.joblib"
    
    joblib.dump(scaler, scaler_path)
    joblib.dump(encoders, encoders_path)
    
    print(f"Preprocessing artifacts saved:")
    print(f"  Scaler: {scaler_path}")
    print(f"  Encoders: {encoders_path}")
    
    return str(scaler_path), str(encoders_path)


def load_preprocessing_artifacts(filepath_prefix=None):
    """
    Load preprocessing artifacts.
    
    Args:
        filepath_prefix (str): Prefix for filepath
        
    Returns:
        tuple: (scaler, encoders)
    """
    if filepath_prefix is None:
        filepath_prefix = MODELS_DIR / "preprocessing"
    
    filepath_prefix = Path(filepath_prefix)
    
    scaler_path = filepath_prefix.parent / f"{filepath_prefix.name}_scaler.joblib"
    encoders_path = filepath_prefix.parent / f"{filepath_prefix.name}_encoders.joblib"
    
    scaler = joblib.load(scaler_path)
    encoders = joblib.load(encoders_path)
    
    print("Preprocessing artifacts loaded successfully!")
    return scaler, encoders
