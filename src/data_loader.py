"""
Data loading utilities for the fake product detection system.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from config import RAW_DATA_DIR, RANDOM_SEED


def load_data(filepath):
    """
    Load data from CSV file.
    
    Args:
        filepath (str): Path to CSV file
        
    Returns:
        pd.DataFrame: Loaded dataframe
    """
    try:
        df = pd.read_csv(filepath)
        print(f"Data loaded successfully. Shape: {df.shape}")
        return df
    except FileNotFoundError:
        print(f"File not found: {filepath}")
        return None
    except Exception as e:
        print(f"Error loading data: {e}")
        return None


def generate_sample_data(n_samples=1000, filepath=None):
    """
    Generate sample dataset for development and testing.
    
    Args:
        n_samples (int): Number of samples to generate
        filepath (str): Path to save the generated data
        
    Returns:
        pd.DataFrame: Generated sample dataframe
    """
    np.random.seed(RANDOM_SEED)
    
    brands = ['BrandA', 'BrandB', 'BrandC', 'BrandD', 'BrandE']
    categories = ['Electronics', 'Fashion', 'Accessories', 'Home', 'Sports']
    sources = ['Amazon', 'eBay', 'Unknown', 'Official', 'Marketplace']
    
    # Generate sample data
    data = {
        'product_name': [f'Product_{i}' for i in range(n_samples)],
        'brand': np.random.choice(brands, n_samples),
        'category': np.random.choice(categories, n_samples),
        'price': np.random.uniform(10, 500, n_samples).round(2),
        'rating': np.random.uniform(1, 5, n_samples).round(1),
        'review_count': np.random.randint(0, 1000, n_samples),
        'reviews_text': [f'Review text for product {i}' for i in range(n_samples)],
        'product_description': [f'Description for product {i}' for i in range(n_samples)],
        'seller_rating': np.random.uniform(1, 5, n_samples).round(1),
        'source': np.random.choice(sources, n_samples),
        'is_fake': np.random.choice([0, 1], n_samples, p=[0.6, 0.4])
    }
    
    df = pd.DataFrame(data)
    
    if filepath:
        df.to_csv(filepath, index=False)
        print(f"Sample data saved to {filepath}")
    
    return df


def split_data(df, test_size=0.2, val_size=0.1, random_state=RANDOM_SEED):
    """
    Split data into train, validation, and test sets.
    
    Args:
        df (pd.DataFrame): Input dataframe
        test_size (float): Test set proportion
        val_size (float): Validation set proportion
        random_state (int): Random seed
        
    Returns:
        tuple: (train_df, val_df, test_df)
    """
    from sklearn.model_selection import train_test_split
    
    # First split: train+val vs test
    train_val, test = train_test_split(
        df, test_size=test_size, random_state=random_state, stratify=df['is_fake']
    )
    
    # Second split: train vs val
    val_ratio = val_size / (1 - test_size)
    train, val = train_test_split(
        train_val, test_size=val_ratio, random_state=random_state, stratify=train_val['is_fake']
    )
    
    print(f"Train: {train.shape[0]}, Val: {val.shape[0]}, Test: {test.shape[0]}")
    
    return train, val, test


def get_data_info(df):
    """
    Print basic information about the dataset.
    
    Args:
        df (pd.DataFrame): Input dataframe
    """
    print("\n=== Dataset Info ===")
    print(f"Shape: {df.shape}")
    print(f"\nData Types:\n{df.dtypes}")
    print(f"\nMissing Values:\n{df.isnull().sum()}")
    print(f"\nTarget Distribution:\n{df['is_fake'].value_counts()}")
    print(f"\nBasic Statistics:\n{df.describe()}")
