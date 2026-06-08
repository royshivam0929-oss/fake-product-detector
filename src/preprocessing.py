"""
Data preprocessing utilities for the fake product detection system.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from config import MISSING_VALUE_THRESHOLD, CATEGORICAL_FEATURES, NUMERICAL_FEATURES, TARGET_VARIABLE


def handle_missing_values(df, threshold=MISSING_VALUE_THRESHOLD):
    """
    Handle missing values in the dataframe.
    
    Args:
        df (pd.DataFrame): Input dataframe
        threshold (float): Drop features with missing values > threshold
        
    Returns:
        pd.DataFrame: Dataframe with missing values handled
    """
    # Calculate missing percentage
    missing_percent = df.isnull().sum() / len(df)
    
    # Drop columns with high missing percentage
    cols_to_drop = missing_percent[missing_percent > threshold].index
    df = df.drop(columns=cols_to_drop)
    print(f"Dropped columns with >{threshold*100}% missing: {list(cols_to_drop)}")
    
    # Fill remaining missing values
    # Numerical: median
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    for col in numerical_cols:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].median(), inplace=True)
    
    # Categorical: mode
    categorical_cols = df.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].mode()[0] if len(df[col].mode()) > 0 else 'Unknown', inplace=True)
    
    print("Missing values handled successfully.")
    return df


def encode_categorical_features(df, categorical_features=CATEGORICAL_FEATURES, fit_encoder=None):
    """
    Encode categorical features using LabelEncoder.
    
    Args:
        df (pd.DataFrame): Input dataframe
        categorical_features (list): List of categorical feature names
        fit_encoder (dict): Pre-fitted encoders (for test set)
        
    Returns:
        tuple: (encoded_df, encoders_dict)
    """
    df = df.copy()
    encoders = {}
    
    for feature in categorical_features:
        if feature not in df.columns:
            continue
            
        if fit_encoder and feature in fit_encoder:
            # Use pre-fitted encoder
            encoders[feature] = fit_encoder[feature]
            df[feature] = fit_encoder[feature].transform(df[feature].astype(str))
        else:
            # Fit new encoder
            encoder = LabelEncoder()
            df[feature] = encoder.fit_transform(df[feature].astype(str))
            encoders[feature] = encoder
    
    print(f"Encoded categorical features: {categorical_features}")
    return df, encoders


def normalize_numerical_features(df, numerical_features=NUMERICAL_FEATURES, fit_scaler=None):
    """
    Normalize numerical features using StandardScaler.
    
    Args:
        df (pd.DataFrame): Input dataframe
        numerical_features (list): List of numerical feature names
        fit_scaler (StandardScaler): Pre-fitted scaler (for test set)
        
    Returns:
        tuple: (normalized_df, scaler)
    """
    df = df.copy()
    
    if fit_scaler is None:
        fit_scaler = StandardScaler()
        df[numerical_features] = fit_scaler.fit_transform(df[numerical_features])
    else:
        df[numerical_features] = fit_scaler.transform(df[numerical_features])
    
    print(f"Normalized numerical features: {numerical_features}")
    return df, fit_scaler


def remove_duplicates(df):
    """
    Remove duplicate rows from dataframe.
    
    Args:
        df (pd.DataFrame): Input dataframe
        
    Returns:
        pd.DataFrame: Dataframe with duplicates removed
    """
    initial_shape = df.shape[0]
    df = df.drop_duplicates()
    removed = initial_shape - df.shape[0]
    print(f"Removed {removed} duplicate rows.")
    return df


def remove_outliers(df, numerical_features=NUMERICAL_FEATURES, method='iqr', threshold=1.5):
    """
    Remove outliers using IQR or Z-score method.
    
    Args:
        df (pd.DataFrame): Input dataframe
        numerical_features (list): Numerical features to check
        method (str): 'iqr' or 'zscore'
        threshold (float): IQR multiplier or Z-score threshold
        
    Returns:
        pd.DataFrame: Dataframe with outliers removed
    """
    df = df.copy()
    initial_shape = df.shape[0]
    
    if method == 'iqr':
        for feature in numerical_features:
            if feature not in df.columns:
                continue
            Q1 = df[feature].quantile(0.25)
            Q3 = df[feature].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - threshold * IQR
            upper_bound = Q3 + threshold * IQR
            df = df[(df[feature] >= lower_bound) & (df[feature] <= upper_bound)]
    
    elif method == 'zscore':
        from scipy import stats
        z_scores = np.abs(stats.zscore(df[numerical_features].fillna(df[numerical_features].mean())))
        df = df[(z_scores < threshold).all(axis=1)]
    
    removed = initial_shape - df.shape[0]
    print(f"Removed {removed} outlier rows using {method} method.")
    return df


def preprocess_data(df, categorical_features=CATEGORICAL_FEATURES, 
                   numerical_features=NUMERICAL_FEATURES, fit_scaler=None, encoders=None):
    """
    Complete preprocessing pipeline.
    
    Args:
        df (pd.DataFrame): Input dataframe
        categorical_features (list): Categorical features
        numerical_features (list): Numerical features
        fit_scaler (StandardScaler): Pre-fitted scaler for test set
        encoders (dict): Pre-fitted encoders for test set
        
    Returns:
        tuple: (preprocessed_df, scaler, encoders)
    """
    print("Starting data preprocessing...")
    
    # Remove duplicates
    df = remove_duplicates(df)
    
    # Handle missing values
    df = handle_missing_values(df)
    
    # Remove outliers
    df = remove_outliers(df)
    
    # Encode categorical features
    df, encoders = encode_categorical_features(df, categorical_features, encoders)
    
    # Normalize numerical features
    df, scaler = normalize_numerical_features(df, numerical_features, fit_scaler)
    
    print("Preprocessing completed successfully!")
    return df, scaler, encoders
