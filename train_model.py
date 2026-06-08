"""
Main script to run the complete fake product detection pipeline.

This script demonstrates the full workflow:
1. Load/generate sample data
2. Preprocess data
3. Engineer features
4. Train models
5. Evaluate models
6. Save artifacts
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import RANDOM_SEED, TEST_SIZE, VAL_SIZE, MODELS_DIR
from src.data_loader import load_data, generate_sample_data, split_data, get_data_info
from src.preprocessing import preprocess_data
from src.feature_engineering import engineer_features, get_feature_importance_analysis
from src.model_training import (
    train_models, cross_validate_model, hyperparameter_tuning,
    save_model, save_preprocessing_artifacts
)
from src.model_evaluation import evaluate_multiple_models, generate_evaluation_report


def main():
    """Run the complete pipeline."""
    print("\n" + "="*70)
    print("FAKE PRODUCT DETECTION - COMPLETE PIPELINE")
    print("="*70 + "\n")
    
    # Step 1: Data Loading
    print("STEP 1: Loading Data")
    print("-" * 70)
    
    # Try to load existing data, if not, generate sample data
    data_path = PROJECT_ROOT / "data" / "raw" / "products.csv"
    
    if data_path.exists():
        print(f"Loading data from {data_path}...")
        df = load_data(str(data_path))
    else:
        print("Generating sample dataset...")
        df = generate_sample_data(n_samples=1000, filepath=str(data_path))
    
    if df is None:
        print("Error: Could not load data!")
        return
    
    get_data_info(df)
    
    # Step 2: Train-Val-Test Split
    print("\n" + "STEP 2: Data Splitting")
    print("-" * 70)
    
    train_df, val_df, test_df = split_data(df, test_size=TEST_SIZE, val_size=VAL_SIZE)
    
    # Step 3: Preprocessing
    print("\n" + "STEP 3: Data Preprocessing")
    print("-" * 70)
    
    train_processed, train_scaler, train_encoders = preprocess_data(train_df)
    val_processed, _, _ = preprocess_data(val_df, fit_scaler=train_scaler, encoders=train_encoders)
    test_processed, _, _ = preprocess_data(test_df, fit_scaler=train_scaler, encoders=train_encoders)
    
    # Step 4: Feature Engineering
    print("\n" + "STEP 4: Feature Engineering")
    print("-" * 70)
    
    train_features = engineer_features(train_processed)
    val_features = engineer_features(val_processed)
    test_features = engineer_features(test_processed)
    
    # Prepare features and labels - select only numeric features
    target_col = 'is_fake'
    # Select only numeric columns, excluding the target
    numeric_cols = train_features.select_dtypes(include=[np.number]).columns.tolist()
    if target_col in numeric_cols:
        numeric_cols.remove(target_col)
    
    X_train = train_features[numeric_cols].fillna(0).values
    y_train = train_features[target_col].values
    
    X_val = val_features[numeric_cols].fillna(0).values
    y_val = val_features[target_col].values
    
    X_test = test_features[numeric_cols].fillna(0).values
    y_test = test_features[target_col].values
    
    feature_cols = numeric_cols
    
    print(f"Features shape: {X_train.shape}")
    print(f"Target distribution (Train): {np.bincount(y_train)}")
    print(f"Target distribution (Test): {np.bincount(y_test)}")
    
    # Step 5: Model Training
    print("\n" + "STEP 5: Training Models")
    print("-" * 70)
    
    models = train_models(X_train, y_train)
    
    # Step 6: Cross-Validation
    print("\n" + "STEP 6: Cross-Validation")
    print("-" * 70)
    
    for model_name, model in models.items():
        print(f"\nCross-validating {model_name}...")
        cross_validate_model(model, X_train, y_train)
    
    # Step 7: Hyperparameter Tuning (Optional - commented out as it takes time)
    # print("\n" + "STEP 7: Hyperparameter Tuning")
    # print("-" * 70)
    # 
    # print("Tuning Random Forest...")
    # rf_tuned = hyperparameter_tuning(X_train, y_train, 'random_forest', cv=3)
    # models['random_forest_tuned'] = rf_tuned.best_estimator_
    
    # Step 8: Model Evaluation
    print("\n" + "STEP 8: Model Evaluation")
    print("-" * 70)
    
    results, predictions = evaluate_multiple_models(models, X_test, y_test)
    
    # Step 9: Feature Importance
    print("\n" + "STEP 9: Feature Importance Analysis")
    print("-" * 70)
    
    for model_name, model in models.items():
        print(f"\n{model_name.upper()}:")
        get_feature_importance_analysis(model, feature_cols, top_n=10)
    
    # Step 10: Save Models and Artifacts
    print("\n" + "STEP 10: Saving Models and Artifacts")
    print("-" * 70)
    
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    
    for model_name, model in models.items():
        save_model(model, model_name)
    
    # Save preprocessing artifacts and feature list
    save_preprocessing_artifacts(train_scaler, train_encoders)
    
    # Save feature column names for consistency in predictions
    import json
    feature_metadata = {
        'feature_names': feature_cols,
        'num_features': len(feature_cols)
    }
    metadata_path = MODELS_DIR / 'feature_metadata.json'
    with open(metadata_path, 'w') as f:
        json.dump(feature_metadata, f, indent=2)
    print(f"Feature metadata saved to {metadata_path}")
    print(f"Feature count: {len(feature_cols)}")
    
    # Step 11: Generate Comprehensive Report
    print("\n" + "STEP 11: Generating Evaluation Report")
    print("-" * 70)
    
    report, fig = generate_evaluation_report(
        models, X_test, y_test,
        save_path=str(PROJECT_ROOT / "evaluation_report.png")
    )
    
    print("\n" + "="*70)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*70)
    print("\nNext steps:")
    print("1. Review the evaluation report: evaluation_report.png")
    print("2. Start the Flask app: python app/app.py")
    print("3. Access the web interface at: http://localhost:5000")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
