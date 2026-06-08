import os
from pathlib import Path

# Project directories
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
SRC_DIR = PROJECT_ROOT / "src"
APP_DIR = PROJECT_ROOT / "app"

# Model configuration
MODEL_CONFIG = {
    "random_forest": {
        "n_estimators": 100,
        "max_depth": 20,
        "min_samples_split": 5,
        "min_samples_leaf": 2,
        "random_state": 42,
    },
    "xgboost": {
        "n_estimators": 100,
        "max_depth": 7,
        "learning_rate": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
    },
    "logistic_regression": {
        "max_iter": 1000,
        "random_state": 42,
        "solver": "lbfgs",
    }
}

# Feature engineering config
TEXT_MAX_FEATURES = 100
SENTIMENT_SCALE = 5
REVIEW_ANALYSIS_SAMPLE_SIZE = 100

# Flask configuration
FLASK_ENV = os.getenv("FLASK_ENV", "development")
DEBUG = FLASK_ENV == "development"
SECRET_KEY = os.getenv("SECRET_KEY", "fake-product-detection-secret-key")
UPLOAD_FOLDER = PROJECT_ROOT / "uploads"

# Ensure upload folder exists
UPLOAD_FOLDER.mkdir(exist_ok=True)

# Data preprocessing configuration
MISSING_VALUE_THRESHOLD = 0.5  # Drop features with >50% missing values
CATEGORICAL_FEATURES = ["brand", "category", "source"]
NUMERICAL_FEATURES = ["price", "rating", "review_count"]
TARGET_VARIABLE = "is_fake"

# Cross-validation
CV_FOLDS = 5
TEST_SIZE = 0.2
VAL_SIZE = 0.1

# Random seed for reproducibility
RANDOM_SEED = 42
