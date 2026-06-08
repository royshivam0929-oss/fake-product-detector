"""
Flask web application for fake product detection.
"""

import os
import sys
import json
from pathlib import Path
from flask import Flask, render_template, request, jsonify
import numpy as np
import pandas as pd
import joblib
from werkzeug.utils import secure_filename

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import (
    DEBUG, SECRET_KEY, UPLOAD_FOLDER, 
    CATEGORICAL_FEATURES, NUMERICAL_FEATURES, MODELS_DIR
)
from src.preprocessing import preprocess_data
from src.feature_engineering import engineer_features
from src.utils import (
    prepare_prediction_data, create_prediction_explanation,
    get_prediction_risk_level, validate_prediction_input
)

# Initialize Flask app
app = Flask(__name__, 
           template_folder=Path(__file__).parent / 'templates',
           static_folder=Path(__file__).parent / 'static')

app.config['SECRET_KEY'] = SECRET_KEY
app.config['DEBUG'] = DEBUG
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Global variables for loaded models
loaded_models = {}
scaler = None
encoders = None
feature_names = None  # Store the exact feature names from training


def load_models():
    """Load trained models and preprocessing artifacts."""
    global loaded_models, scaler, encoders, feature_names
    
    try:
        # Try to load preprocessed models
        models_path = Path(MODELS_DIR)
        
        if (models_path / 'xgboost_model.joblib').exists():
            loaded_models['xgboost'] = joblib.load(models_path / 'xgboost_model.joblib')
            print("✓ XGBoost model loaded")
        
        if (models_path / 'random_forest_model.joblib').exists():
            loaded_models['random_forest'] = joblib.load(models_path / 'random_forest_model.joblib')
            print("✓ Random Forest model loaded")
        
        if (models_path / 'logistic_regression_model.joblib').exists():
            loaded_models['logistic_regression'] = joblib.load(models_path / 'logistic_regression_model.joblib')
            print("✓ Logistic Regression model loaded")
        
        # Load preprocessing artifacts
        if (models_path / 'preprocessing_scaler.joblib').exists():
            scaler = joblib.load(models_path / 'preprocessing_scaler.joblib')
            print("✓ Scaler loaded")
        
        if (models_path / 'preprocessing_encoders.joblib').exists():
            encoders = joblib.load(models_path / 'preprocessing_encoders.joblib')
            print("✓ Encoders loaded")
        
        # Load feature metadata
        metadata_path = models_path / 'feature_metadata.json'
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
                feature_names = metadata.get('feature_names', [])
                print(f"✓ Feature metadata loaded ({len(feature_names)} features)")
        
        return len(loaded_models) > 0
    
    except Exception as e:
        print(f"Error loading models: {e}")
        return False


@app.route('/')
def index():
    """Render home page."""
    models_available = len(loaded_models) > 0
    model_names = list(loaded_models.keys()) if models_available else []
    return render_template('index.html', 
                         models_available=models_available,
                         model_names=model_names)


@app.route('/predict', methods=['POST'])
def predict():
    """
    Handle prediction requests.
    
    Expected JSON:
    {
        "product_name": "...",
        "brand": "...",
        "price": 99.99,
        "rating": 4.5,
        "review_count": 100,
        "reviews_text": "...",
        "product_description": "...",
        "seller_rating": 4.8,
        "source": "...",
        "model": "xgboost"
    }
    """
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        # Get selected model
        model_name = data.get('model', 'xgboost')
        if model_name not in loaded_models:
            return jsonify({'error': f'Model {model_name} not available'}), 400
        
        # Validate input
        is_valid, validation_msg = validate_prediction_input(data, CATEGORICAL_FEATURES + NUMERICAL_FEATURES)
        if not is_valid:
            return jsonify({'error': validation_msg}), 400
        
        try:
            # Step 1: Create DataFrame with proper types
            df = pd.DataFrame([data])
            
            # Convert numeric columns to float
            for col in NUMERICAL_FEATURES:
                if col in df.columns:
                    try:
                        df[col] = pd.to_numeric(df[col], errors='coerce')
                    except:
                        pass
            
            # Convert categorical columns to lowercase strings for consistency
            for col in CATEGORICAL_FEATURES:
                if col in df.columns:
                    df[col] = df[col].astype(str).str.lower()
            
            # Step 2: Apply saved encoders to categorical features
            df_processed = df.copy()
            if encoders:
                for col, encoder in encoders.items():
                    if col in df_processed.columns:
                        try:
                            # Get known classes from encoder
                            known_classes = set(encoder.classes_)
                            values = df_processed[col].astype(str).str.lower()
                            
                            # Map unknown values to the most common (first) class
                            values = values.apply(
                                lambda x: x if x in known_classes else encoder.classes_[0]
                            )
                            df_processed[col] = encoder.transform(values)
                        except Exception as e:
                            print(f"Warning: Could not encode {col}: {e}")
                            continue
            
            # Step 3: Apply scaler to numerical features
            if scaler:
                for col in NUMERICAL_FEATURES:
                    if col in df_processed.columns and pd.notna(df_processed[col]).any():
                        try:
                            # Scale the value
                            scaled_val = scaler.transform([[df_processed[col].values[0]]])[0][0]
                            df_processed[col] = scaled_val
                        except:
                            df_processed[col] = df_processed[col].fillna(0)
            
            # Step 4: Feature engineering on preprocessed data
            df_engineered = engineer_features(df_processed)
            
            # Step 5: Use the EXACT feature names from training
            if feature_names:
                # Create a dataframe with all required features, filled with 0 for missing ones
                X_df = pd.DataFrame(0, index=df_engineered.index, columns=feature_names)
                
                # Fill in the features that exist in the engineered data
                for col in feature_names:
                    if col in df_engineered.columns:
                        X_df[col] = df_engineered[col].fillna(0)
                
                X = X_df.values
                feature_cols_to_use = feature_names
            else:
                # Fallback: use numeric features if metadata not available
                numeric_features = df_engineered.select_dtypes(include=[np.number]).columns.tolist()
                if 'is_fake' in numeric_features:
                    numeric_features.remove('is_fake')
                X = df_engineered[numeric_features].fillna(0).values
                feature_cols_to_use = numeric_features
            
            # Step 6: Make prediction
            model = loaded_models[model_name]
            prediction = model.predict(X)[0]
            probability = model.predict_proba(X)[0][1]
            
            # Get feature importance if available
            feature_importance = None
            if hasattr(model, 'feature_importances_'):
                importances = model.feature_importances_
                top_indices = np.argsort(importances)[-5:][::-1]
                feature_importance = {
                    feature_cols_to_use[i]: float(importances[i]) 
                    for i in top_indices if i < len(feature_cols_to_use)
                }
            
            # Create explanation
            explanation = create_prediction_explanation(
                prediction, probability, feature_cols_to_use, feature_importance
            )
            
            # Get risk level
            risk_level = get_prediction_risk_level(probability)
            explanation['risk_level'] = risk_level
            
            return jsonify({
                'success': True,
                'model_used': model_name,
                'prediction': int(prediction),
                'explanation': explanation
            })
        
        except Exception as e:
            return jsonify({'error': f'Prediction error: {str(e)}'}), 500
    
    except Exception as e:
        return jsonify({'error': f'Request processing error: {str(e)}'}), 500


@app.route('/batch-predict', methods=['POST'])
def batch_predict():
    """
    Handle batch prediction from CSV file.
    
    Expected: CSV file upload
    """
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not file.filename.endswith('.csv'):
            return jsonify({'error': 'Only CSV files are supported'}), 400
        
        # Get selected model
        model_name = request.form.get('model', 'xgboost')
        if model_name not in loaded_models:
            return jsonify({'error': f'Model {model_name} not available'}), 400
        
        # Read CSV
        try:
            df = pd.read_csv(file)
        except Exception as e:
            return jsonify({'error': f'Error reading CSV: {str(e)}'}), 400
        
        # Make predictions
        predictions = []
        model = loaded_models[model_name]
        
        for idx, row in df.iterrows():
            try:
                # Prepare data
                row_dict = row.to_dict()
                df_row = pd.DataFrame([row_dict])
                
                # Step 1: Convert numeric columns to float
                for col in NUMERICAL_FEATURES:
                    if col in df_row.columns:
                        try:
                            df_row[col] = pd.to_numeric(df_row[col], errors='coerce')
                        except:
                            pass
                
                # Step 2: Convert categorical columns to lowercase strings
                for col in CATEGORICAL_FEATURES:
                    if col in df_row.columns:
                        df_row[col] = df_row[col].astype(str).str.lower()
                
                # Step 3: Apply saved encoders
                df_processed = df_row.copy()
                if encoders:
                    for col, encoder in encoders.items():
                        if col in df_processed.columns:
                            try:
                                known_classes = set(encoder.classes_)
                                values = df_processed[col].astype(str).str.lower()
                                values = values.apply(
                                    lambda x: x if x in known_classes else encoder.classes_[0]
                                )
                                df_processed[col] = encoder.transform(values)
                            except:
                                continue
                
                # Step 4: Apply scaler
                if scaler:
                    for col in NUMERICAL_FEATURES:
                        if col in df_processed.columns and pd.notna(df_processed[col]).any():
                            try:
                                scaled_val = scaler.transform([[df_processed[col].values[0]]])[0][0]
                                df_processed[col] = scaled_val
                            except:
                                df_processed[col] = df_processed[col].fillna(0)
                
                # Step 5: Feature engineering
                df_engineered = engineer_features(df_processed)
                
                # Step 6: Use exact feature names from training
                if feature_names:
                    X_df = pd.DataFrame(0, index=df_engineered.index, columns=feature_names)
                    for col in feature_names:
                        if col in df_engineered.columns:
                            X_df[col] = df_engineered[col].fillna(0)
                    X = X_df.values
                else:
                    numeric_features = df_engineered.select_dtypes(include=[np.number]).columns.tolist()
                    if 'is_fake' in numeric_features:
                        numeric_features.remove('is_fake')
                    X = df_engineered[numeric_features].fillna(0).values
                
                # Step 7: Predict
                pred = model.predict(X)[0]
                proba = model.predict_proba(X)[0][1]
                
                predictions.append({
                    'row_index': int(idx),
                    'prediction': int(pred),
                    'probability': float(proba),
                    'label': 'FAKE' if pred == 1 else 'GENUINE'
                })
            
            except Exception as e:
                predictions.append({
                    'row_index': int(idx),
                    'error': str(e)
                })
        
        # Create summary
        fake_count = sum(1 for p in predictions if p.get('prediction') == 1)
        genuine_count = sum(1 for p in predictions if p.get('prediction') == 0)
        
        return jsonify({
            'success': True,
            'model_used': model_name,
            'total_predictions': len(predictions),
            'fake_count': fake_count,
            'genuine_count': genuine_count,
            'predictions': predictions
        })
    
    except Exception as e:
        return jsonify({'error': f'Batch prediction error: {str(e)}'}), 500


@app.route('/model-info', methods=['GET'])
def model_info():
    """Get information about available models."""
    return jsonify({
        'available_models': list(loaded_models.keys()),
        'models_loaded': len(loaded_models),
        'preprocessing_artifacts_loaded': scaler is not None and encoders is not None
    })


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'models_available': len(loaded_models) > 0,
        'model_count': len(loaded_models)
    })


@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors."""
    return jsonify({'error': 'Endpoint not found'}), 404


@app.errorhandler(500)
def server_error(error):
    """Handle 500 errors."""
    return jsonify({'error': 'Internal server error'}), 500


if __name__ == '__main__':
    print("="*50)
    print("Fake Product Detection System - Flask App")
    print("="*50)
    
    # Load models
    print("\nLoading models...")
    if load_models():
        print(f"✓ Successfully loaded {len(loaded_models)} model(s)")
    else:
        print("⚠ No trained models found. Train models first!")
    
    print("\nStarting Flask application...")
    print(f"Debug mode: {DEBUG}")
    print("Navigate to: http://localhost:5000")
    print("="*50)
    
    # Run app
    app.run(host='0.0.0.0', port=5000, debug=DEBUG)
