"""
Feature engineering utilities for the fake product detection system.
"""

import pandas as pd
import numpy as np
from nltk.sentiment import SentimentIntensityAnalyzer
from textblob import TextBlob
import warnings
warnings.filterwarnings('ignore')


def extract_text_features(df, text_column='reviews_text'):
    """
    Extract text-based features from reviews.
    
    Args:
        df (pd.DataFrame): Input dataframe
        text_column (str): Name of the text column
        
    Returns:
        pd.DataFrame: Dataframe with new text features
    """
    df = df.copy()
    
    if text_column not in df.columns:
        print(f"Warning: Column '{text_column}' not found.")
        return df
    
    # Fill NaN values
    df[text_column] = df[text_column].fillna('')
    
    # Text length
    df['review_length'] = df[text_column].str.len()
    
    # Word count
    df['word_count'] = df[text_column].str.split().str.len()
    
    # Unique words ratio
    df['unique_words_ratio'] = df[text_column].apply(
        lambda x: len(set(x.split())) / (len(x.split()) + 1)
    )
    
    print(f"Extracted text features from '{text_column}'")
    return df


def analyze_sentiment(df, text_column='reviews_text', method='vader'):
    """
    Perform sentiment analysis on text column.
    
    Args:
        df (pd.DataFrame): Input dataframe
        text_column (str): Name of the text column
        method (str): 'vader' or 'textblob'
        
    Returns:
        pd.DataFrame: Dataframe with sentiment features
    """
    df = df.copy()
    
    if text_column not in df.columns:
        print(f"Warning: Column '{text_column}' not found.")
        return df
    
    df[text_column] = df[text_column].fillna('')
    
    if method == 'vader':
        try:
            sia = SentimentIntensityAnalyzer()
            sentiments = df[text_column].apply(lambda x: sia.polarity_scores(x))
            df['sentiment_positive'] = sentiments.apply(lambda x: x.get('pos', 0))
            df['sentiment_negative'] = sentiments.apply(lambda x: x.get('neg', 0))
            df['sentiment_neutral'] = sentiments.apply(lambda x: x.get('neu', 0))
            df['sentiment_compound'] = sentiments.apply(lambda x: x.get('compound', 0))
        except Exception as e:
            print(f"Error in VADER sentiment analysis: {e}")
    
    elif method == 'textblob':
        df['sentiment_polarity'] = df[text_column].apply(
            lambda x: TextBlob(x).sentiment.polarity
        )
        df['sentiment_subjectivity'] = df[text_column].apply(
            lambda x: TextBlob(x).sentiment.subjectivity
        )
    
    print(f"Sentiment analysis completed using {method} method")
    return df


def create_price_features(df, price_column='price', rating_column='rating'):
    """
    Create price-related anomaly features.
    
    Args:
        df (pd.DataFrame): Input dataframe
        price_column (str): Name of the price column
        rating_column (str): Name of the rating column
        
    Returns:
        pd.DataFrame: Dataframe with price features
    """
    df = df.copy()
    
    if price_column not in df.columns:
        print(f"Warning: Column '{price_column}' not found.")
        return df
    
    # Price quartiles
    df['price_quartile'] = pd.qcut(df[price_column], q=4, labels=False, duplicates='drop')
    
    # Unusual price point (either very cheap or very expensive)
    df['unusual_price'] = ((df[price_column] < df[price_column].quantile(0.1)) | 
                           (df[price_column] > df[price_column].quantile(0.9))).astype(int)
    
    # Price-to-rating ratio anomaly
    if rating_column in df.columns:
        df['price_rating_ratio'] = df[price_column] / (df[rating_column] + 1)
        df['low_price_high_rating'] = (
            (df[price_column] < df[price_column].quantile(0.25)) & 
            (df[rating_column] > df[rating_column].quantile(0.75))
        ).astype(int)
    
    print("Created price-related features")
    return df


def create_rating_features(df, rating_column='rating', review_count_column='review_count'):
    """
    Create rating-related features.
    
    Args:
        df (pd.DataFrame): Input dataframe
        rating_column (str): Name of the rating column
        review_count_column (str): Name of the review count column
        
    Returns:
        pd.DataFrame: Dataframe with rating features
    """
    df = df.copy()
    
    if rating_column not in df.columns:
        print(f"Warning: Column '{rating_column}' not found.")
        return df
    
    # Perfect rating flag
    df['perfect_rating'] = (df[rating_column] == 5.0).astype(int)
    
    # Very low rating flag
    df['very_low_rating'] = (df[rating_column] < 2.0).astype(int)
    
    # Limited reviews with high rating (suspicious)
    if review_count_column in df.columns:
        df['few_reviews_high_rating'] = (
            (df[review_count_column] < 10) & 
            (df[rating_column] >= 4.5)
        ).astype(int)
        
        # Review to rating ratio
        df['review_count_log'] = np.log1p(df[review_count_column])
    
    print("Created rating-related features")
    return df


def create_seller_features(df, seller_rating_column='seller_rating'):
    """
    Create seller reputation features.
    
    Args:
        df (pd.DataFrame): Input dataframe
        seller_rating_column (str): Name of the seller rating column
        
    Returns:
        pd.DataFrame: Dataframe with seller features
    """
    df = df.copy()
    
    if seller_rating_column not in df.columns:
        print(f"Warning: Column '{seller_rating_column}' not found.")
        return df
    
    # Low seller rating flag
    df['low_seller_rating'] = (df[seller_rating_column] < 3.0).astype(int)
    
    # Seller rating categories
    df['seller_rating_category'] = pd.cut(df[seller_rating_column], 
                                          bins=[0, 2, 3, 4, 5], 
                                          labels=[0, 1, 2, 3])
    
    print("Created seller-related features")
    return df


def engineer_features(df, text_column='reviews_text', description_column='product_description'):
    """
    Complete feature engineering pipeline.
    
    Args:
        df (pd.DataFrame): Input dataframe
        text_column (str): Name of the reviews text column
        description_column (str): Name of the description column
        
    Returns:
        pd.DataFrame: Dataframe with engineered features
    """
    print("Starting feature engineering...")
    
    # Text features from reviews
    if text_column in df.columns:
        df = extract_text_features(df, text_column)
        df = analyze_sentiment(df, text_column)
    
    # Text features from description
    if description_column in df.columns:
        df = extract_text_features(df, description_column)
    
    # Price features
    df = create_price_features(df)
    
    # Rating features
    df = create_rating_features(df)
    
    # Seller features
    df = create_seller_features(df)
    
    print("Feature engineering completed!")
    return df


def get_feature_importance_analysis(model, feature_names, top_n=10):
    """
    Extract and display feature importance.
    
    Args:
        model: Trained model
        feature_names (list): List of feature names
        top_n (int): Number of top features to display
        
    Returns:
        dict: Feature importance mapping
    """
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1][:top_n]
        
        importance_dict = {
            feature_names[i]: importances[i] 
            for i in indices
        }
        
        print("\nTop Feature Importances:")
        for feature, importance in importance_dict.items():
            print(f"  {feature}: {importance:.4f}")
        
        return importance_dict
    else:
        print("Model does not have feature_importances_ attribute")
        return {}
