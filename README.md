# Fake Product Detection System

A machine learning-based system to detect counterfeit products using product attributes, pricing information, ratings, and customer reviews.

## Project Overview

This project demonstrates the practical application of machine learning in combating counterfeit goods by:
- Analyzing product attributes and patterns
- Extracting insights from product descriptions and reviews
- Training multiple ML models for classification
- Deploying the model through a Flask web application

## Project Structure

```
fake-product-detection/
├── data/
│   ├── raw/              # Original dataset
│   └── processed/        # Cleaned and preprocessed data
├── src/
│   ├── data_loader.py    # Data loading utilities
│   ├── preprocessing.py  # Data cleaning and preprocessing
│   ├── feature_engineering.py  # Feature extraction and engineering
│   ├── model_training.py # Model training pipelines
│   ├── model_evaluation.py # Model evaluation metrics
│   └── utils.py          # Utility functions
├── models/               # Trained model artifacts
├── app/
│   ├── app.py           # Flask application
│   ├── templates/       # HTML templates
│   └── static/          # CSS and JavaScript files
├── notebooks/           # Jupyter notebooks for exploration
├── config.py            # Configuration settings
├── requirements.txt     # Project dependencies
└── README.md           # This file
```

## Installation

1. **Clone or setup the project:**
   ```bash
   cd "fake product"
   ```

2. **Create a virtual environment:**
   ```bash
   python -m venv venv
   source venv/Scripts/activate  # On Windows
   # or
   source venv/bin/activate      # On Linux/Mac
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Data Preparation

The project expects a CSV dataset with the following columns:
- `product_name` - Name of the product
- `brand` - Brand name
- `price` - Product price
- `rating` - Product rating
- `review_count` - Number of reviews
- `reviews_text` - Customer review text
- `product_description` - Product description
- `seller_rating` - Seller reputation rating
- `source` - Source/marketplace
- `is_fake` - Target variable (1 for fake, 0 for genuine)

Place raw data in `data/raw/` directory.

## Workflow

### 1. Data Loading and Exploration
```python
from src.data_loader import load_data
from src.utils import explore_data

df = load_data('data/raw/products.csv')
explore_data(df)
```

### 2. Data Preprocessing
```python
from src.preprocessing import preprocess_data

df_processed = preprocess_data(df)
```

### 3. Feature Engineering
```python
from src.feature_engineering import engineer_features

df_features = engineer_features(df_processed)
```

### 4. Model Training
```python
from src.model_training import train_models

models = train_models(df_features)
```

### 5. Model Evaluation
```python
from src.model_evaluation import evaluate_models

metrics = evaluate_models(models, df_features)
```

### 6. Web Application
```bash
python app/app.py
```
Navigate to `http://localhost:5000` to use the prediction interface.

## Models Implemented

- **Logistic Regression** - Baseline model
- **Random Forest** - Ensemble method
- **XGBoost** - Gradient boosting
- **Neural Networks** - Deep learning approach (optional)

## Features Engineering

- Text embeddings from product descriptions
- Sentiment analysis from customer reviews
- Price anomaly detection
- Rating consistency analysis
- Seller reputation features

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- Confusion Matrix

## Hyperparameter Tuning

The system uses:
- Grid Search for parameter optimization
- Cross-validation (k-fold) for robust evaluation
- Early stopping for neural networks

## Deployment

The Flask web application provides:
- Real-time prediction interface
- Batch prediction capability
- Model explanation and confidence scores
- Historical prediction logs

### Running the Flask App

```bash
python app/app.py
```

Default: http://localhost:5000

## Configuration

Edit `config.py` to customize:
- Model hyperparameters
- Feature engineering settings
- Cross-validation fold count
- Test/validation split ratios

## Performance Targets

- Accuracy: > 90%
- Precision: > 88%
- Recall: > 85%
- F1-Score: > 86%

## Next Steps

1. Acquire or upload dataset to `data/raw/`
2. Run data exploration: `python src/data_loader.py`
3. Execute preprocessing pipeline
4. Train and evaluate models
5. Deploy Flask application
6. Collect predictions and feedback

## Dependencies

- pandas, numpy - Data manipulation
- scikit-learn - Machine learning
- xgboost - Gradient boosting
- tensorflow/keras - Neural networks
- nltk, textblob - NLP and sentiment analysis
- flask - Web framework
- matplotlib, seaborn - Visualization

## License

MIT License - Feel free to use and modify as needed.

## Contact

For questions or contributions, please refer to the project documentation.
