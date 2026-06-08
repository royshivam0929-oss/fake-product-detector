# Getting Started Guide

## Overview

Welcome to the **Fake Product Detection System**! This is a complete machine learning project designed to detect counterfeit products using various product attributes and customer feedback analysis.

## Prerequisites

- Python 3.8 or higher
- pip (Python package manager)
- Basic knowledge of Python and machine learning concepts

## Installation

### 1. Set Up Virtual Environment

```bash
# Navigate to project directory
cd "fake product"

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On Linux/Mac:
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

This will install all required packages:
- Data processing: pandas, numpy
- Machine Learning: scikit-learn, xgboost, tensorflow
- NLP: nltk, textblob
- Web Framework: flask
- Visualization: matplotlib, seaborn
- And more...

### 3. Download Required NLTK Data

```bash
python -c "import nltk; nltk.download('vader_lexicon'); nltk.download('punkt')"
```

## Quick Start Workflow

### Step 1: Generate or Prepare Dataset

**Option A: Generate Sample Data**
```bash
python quickstart.py
```

This creates a sample dataset with 1000 product records in `data/raw/products.csv`

**Option B: Use Your Own Dataset**
Place your CSV file in `data/raw/` with the following columns:
- product_name
- brand
- category
- price
- rating
- review_count
- reviews_text
- product_description
- seller_rating
- source
- is_fake (0=Genuine, 1=Fake)

### Step 2: Explore the Data

```bash
python explore_data.py
```

This script will:
- Load and display dataset statistics
- Show target variable distribution
- Generate distribution plots
- Analyze feature correlations
- Create visualization file: `eda_visualizations.png`

### Step 3: Train Models

```bash
python train_model.py
```

This comprehensive script will:
1. Preprocess data (handle missing values, normalize features)
2. Engineer features (text analysis, sentiment, anomalies)
3. Split into train/validation/test sets
4. Train three ML models:
   - Logistic Regression (fast baseline)
   - Random Forest (ensemble method)
   - XGBoost (gradient boosting)
5. Perform cross-validation
6. Evaluate all models
7. Analyze feature importance
8. Save trained models and preprocessing artifacts

**Expected Output:**
- Trained models in `models/` directory
- Preprocessing scaler and encoders
- Evaluation report: `evaluation_report.png`
- Performance metrics for each model

### Step 4: Start Web Application

```bash
python app/app.py
```

The Flask application will start on `http://localhost:5000`

**Features:**
- Single product prediction interface
- Batch prediction from CSV files
- Real-time confidence scores
- Risk level assessment
- Feature importance visualization
- Model performance information

## Project Structure

```
fake-product-detection/
│
├── data/
│   ├── raw/                          # Original datasets
│   └── processed/                    # Cleaned data
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py               # Data loading utilities
│   ├── preprocessing.py             # Data cleaning and preprocessing
│   ├── feature_engineering.py       # Feature extraction
│   ├── model_training.py            # Model training pipeline
│   ├── model_evaluation.py          # Evaluation metrics
│   └── utils.py                     # Helper functions
│
├── models/                           # Trained model artifacts
│
├── app/
│   ├── __init__.py
│   ├── app.py                       # Flask application
│   ├── templates/
│   │   └── index.html              # Web interface
│   └── static/
│       ├── style.css               # Styling
│       └── script.js               # Frontend logic
│
├── notebooks/                        # Jupyter notebooks (optional)
│
├── config.py                         # Configuration settings
├── requirements.txt                  # Dependencies
├── train_model.py                    # Main training script
├── explore_data.py                   # EDA script
├── quickstart.py                     # Quick start helper
├── README.md                         # Project documentation
└── GETTING_STARTED.md               # This file
```

## Dataset Format

### Required Columns

| Column | Type | Description |
|--------|------|-------------|
| product_name | string | Name of the product |
| brand | string | Brand name |
| category | string | Product category (Electronics, Fashion, etc.) |
| price | float | Product price in USD |
| rating | float | Product rating (1-5) |
| review_count | int | Number of customer reviews |
| reviews_text | string | Customer review text |
| product_description | string | Product description |
| seller_rating | float | Seller reputation (1-5) |
| source | string | Where product is sold (Amazon, eBay, etc.) |
| is_fake | int | Target (0=Genuine, 1=Fake) - Only for training |

### Example CSV Format

```csv
product_name,brand,category,price,rating,review_count,reviews_text,product_description,seller_rating,source,is_fake
iPhone 13,Apple,Electronics,799.99,4.8,1500,"Great phone, works perfectly","Latest iPhone model",4.9,Official,0
Luxury Watch,Unknown,Accessories,49.99,4.9,5000,"Amazing quality","Premium luxury watch",2.1,Marketplace,1
```

## Features Engineered

The system automatically extracts and creates:

### Text Features
- Review length and word count
- Unique word ratio
- Sentiment analysis (positive, negative, neutral)
- Polarity and subjectivity scores

### Price Features
- Price quartiles
- Unusual pricing detection
- Price-to-rating anomaly score

### Rating Features
- Perfect rating indicators
- Very low rating flags
- Review-to-rating consistency

### Seller Features
- Low seller rating indicators
- Seller reliability scores

## Models and Algorithms

### 1. Logistic Regression
- Fast inference
- Good for baseline comparison
- Interpretable coefficients

### 2. Random Forest
- Robust to outliers
- Handles non-linear relationships
- Feature importance analysis

### 3. XGBoost
- High accuracy
- Fast training
- Handles imbalanced data well

## Evaluation Metrics

- **Accuracy**: Overall correctness of predictions
- **Precision**: True positives / All predicted positives
- **Recall**: True positives / All actual positives
- **F1-Score**: Harmonic mean of precision and recall
- **ROC-AUC**: Area under the ROC curve
- **Confusion Matrix**: True/False positives/negatives

## Using the Web Application

### Single Product Prediction

1. Fill in product details
2. Select ML model
3. Click "Analyze Product"
4. View results with:
   - Prediction (Genuine/Fake)
   - Confidence score
   - Risk level (Low/Medium/High/Critical)
   - Top contributing features

### Batch Prediction

1. Prepare CSV file with products
2. Upload CSV file
3. Select model
4. View summary statistics and detailed results

## Configuration

Edit `config.py` to customize:

```python
# Model hyperparameters
MODEL_CONFIG = {
    'random_forest': {
        'n_estimators': 100,
        'max_depth': 20,
    },
    ...
}

# Feature engineering
TEXT_MAX_FEATURES = 100
SENTIMENT_SCALE = 5

# Cross-validation
CV_FOLDS = 5
TEST_SIZE = 0.2
```

## Troubleshooting

### Models not found when running app

**Solution:**
```bash
python train_model.py  # Train models first
```

### Out of memory errors with large datasets

**Solution:**
- Reduce batch size in config.py
- Use a smaller sample of data for initial testing
- Increase RAM or use cloud resources

### NLTK data not found

**Solution:**
```bash
python -c "import nltk; nltk.download('vader_lexicon')"
```

### Port 5000 already in use

**Solution:**
Modify `app.py`:
```python
app.run(host='0.0.0.0', port=8000)  # Use different port
```

## Performance Optimization

### For Large Datasets
- Reduce number of cross-validation folds
- Use sampling for hyperparameter tuning
- Enable GPU for XGBoost: `gpu_id=0`

### For Better Accuracy
- Use hyperparameter tuning (uncomment in train_model.py)
- Collect more diverse training data
- Engineer domain-specific features

## Next Steps

1. **Experiment with your data**: Upload your own product dataset
2. **Tune hyperparameters**: Modify MODEL_CONFIG in config.py
3. **Deploy**: Set up production environment
4. **Monitor**: Track prediction performance in production

## Additional Resources

- [Scikit-learn Documentation](https://scikit-learn.org/)
- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [Flask Documentation](https://flask.palletsprojects.com/)
- [NLTK Documentation](https://www.nltk.org/)

## Contributing

To contribute improvements:
1. Test your changes thoroughly
2. Document any new features
3. Follow the existing code style
4. Update configuration as needed

## Support

For issues or questions:
1. Check the README.md for overview
2. Review existing code comments
3. Check troubleshooting section above
4. Examine test files for usage examples

## License

MIT License - Feel free to use and modify as needed

---

**Happy Detecting!** 🛡️

Enjoy using the Fake Product Detection System. With your own data and fine-tuning, this system can achieve high accuracy in identifying counterfeit products.
