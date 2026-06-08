"""
Exploratory Data Analysis Notebook

This notebook demonstrates the workflow for:
1. Loading and exploring the dataset
2. Identifying patterns and anomalies
3. Statistical analysis of features
4. Visualization of data distributions
5. Correlation analysis

To run this as a Jupyter notebook, copy the cell contents into a notebook.
To run as a Python script, execute directly.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys

# Configuration
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import RAW_DATA_DIR
from src.data_loader import load_data, get_data_info

# Set plotting style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

def explore_dataset():
    """Main exploration function."""
    
    print("="*70)
    print("EXPLORATORY DATA ANALYSIS")
    print("="*70 + "\n")
    
    # Load data
    data_path = RAW_DATA_DIR / "products.csv"
    df = load_data(str(data_path))
    
    if df is None:
        print("Error: Could not load dataset!")
        return
    
    # Basic info
    get_data_info(df)
    
    # Distribution of target variable
    print("\n" + "="*70)
    print("TARGET VARIABLE DISTRIBUTION")
    print("="*70)
    target_counts = df['is_fake'].value_counts()
    target_pct = df['is_fake'].value_counts(normalize=True) * 100
    print(f"Genuine Products: {target_counts.get(0, 0)} ({target_pct.get(0, 0):.1f}%)")
    print(f"Fake Products:    {target_counts.get(1, 0)} ({target_pct.get(1, 0):.1f}%)")
    
    # Numerical features analysis
    print("\n" + "="*70)
    print("NUMERICAL FEATURES ANALYSIS")
    print("="*70)
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    for col in numerical_cols:
        if col != 'is_fake':
            print(f"\n{col}:")
            print(f"  Mean: {df[col].mean():.4f}")
            print(f"  Std:  {df[col].std():.4f}")
            print(f"  Min:  {df[col].min():.4f}")
            print(f"  Max:  {df[col].max():.4f}")
    
    # Categorical features analysis
    print("\n" + "="*70)
    print("CATEGORICAL FEATURES ANALYSIS")
    print("="*70)
    categorical_cols = df.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        print(f"\n{col}:")
        print(f"  Unique values: {df[col].nunique()}")
        print(f"  Top 5 values:")
        for val, count in df[col].value_counts().head().items():
            print(f"    {val}: {count}")
    
    # Correlation analysis
    print("\n" + "="*70)
    print("CORRELATION WITH TARGET VARIABLE")
    print("="*70)
    numerical_features = df.select_dtypes(include=[np.number]).columns
    correlations = df[numerical_features].corr()['is_fake'].sort_values(ascending=False)
    print(correlations)
    
    # Create visualizations
    print("\n" + "="*70)
    print("GENERATING VISUALIZATIONS")
    print("="*70)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Target distribution
    df['is_fake'].value_counts().plot(kind='bar', ax=axes[0, 0])
    axes[0, 0].set_title('Target Variable Distribution')
    axes[0, 0].set_ylabel('Count')
    
    # Price distribution
    df[df['is_fake']==0]['price'].hist(ax=axes[0, 1], alpha=0.7, label='Genuine')
    df[df['is_fake']==1]['price'].hist(ax=axes[0, 1], alpha=0.7, label='Fake')
    axes[0, 1].set_title('Price Distribution by Product Type')
    axes[0, 1].legend()
    
    # Rating distribution
    df[df['is_fake']==0]['rating'].hist(ax=axes[1, 0], alpha=0.7, label='Genuine')
    df[df['is_fake']==1]['rating'].hist(ax=axes[1, 0], alpha=0.7, label='Fake')
    axes[1, 0].set_title('Rating Distribution by Product Type')
    axes[1, 0].legend()
    
    # Review count distribution
    df[df['is_fake']==0]['review_count'].hist(ax=axes[1, 1], alpha=0.7, label='Genuine')
    df[df['is_fake']==1]['review_count'].hist(ax=axes[1, 1], alpha=0.7, label='Fake')
    axes[1, 1].set_title('Review Count Distribution by Product Type')
    axes[1, 1].legend()
    
    plt.tight_layout()
    plt.savefig(PROJECT_ROOT / 'eda_visualizations.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: eda_visualizations.png")
    
    print("\n" + "="*70)
    print("EXPLORATION COMPLETE")
    print("="*70 + "\n")


if __name__ == "__main__":
    explore_dataset()
