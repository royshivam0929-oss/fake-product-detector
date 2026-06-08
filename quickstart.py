"""
Quick start guide for the Fake Product Detection System.

This script helps you get started quickly with the project.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import generate_sample_data

def main():
    print("\n" + "="*70)
    print("FAKE PRODUCT DETECTION SYSTEM - QUICK START")
    print("="*70 + "\n")
    
    print("Welcome to the Fake Product Detection System!")
    print("\nThis system will help you identify counterfeit products using ML.\n")
    
    print("QUICK START GUIDE:")
    print("-" * 70)
    print("\n1. GENERATE SAMPLE DATA (if you don't have a dataset)")
    print("   Running: generate_sample_data()\n")
    
    data_path = PROJECT_ROOT / "data" / "raw" / "products.csv"
    df = generate_sample_data(n_samples=1000, filepath=str(data_path))
    
    print("\n2. TRAIN MODELS")
    print("   Run: python train_model.py\n")
    print("   This will:")
    print("   - Preprocess the data")
    print("   - Engineer features")
    print("   - Train multiple ML models")
    print("   - Evaluate performance")
    print("   - Save trained models\n")
    
    print("3. START WEB APPLICATION")
    print("   Run: python app/app.py\n")
    print("   Then open: http://localhost:5000 in your browser\n")
    
    print("4. MAKE PREDICTIONS")
    print("   - Single Prediction: Input product details")
    print("   - Batch Prediction: Upload CSV file with multiple products\n")
    
    print("DATASET FORMAT:")
    print("-" * 70)
    print("""
CSV columns required:
- product_name: Name of the product
- brand: Brand name
- category: Product category
- price: Product price
- rating: Product rating (1-5)
- review_count: Number of customer reviews
- reviews_text: Customer review text
- product_description: Description of the product
- seller_rating: Seller reputation (1-5)
- source: Where product is sold (Amazon, eBay, etc.)
- is_fake: Target variable (0=Genuine, 1=Fake) [Only for training]
    """)
    
    print("FEATURES ENGINEERED:")
    print("-" * 70)
    print("""
The system automatically extracts:
- Text-based features (length, word count, uniqueness)
- Sentiment analysis from reviews
- Price anomalies and unusual pricing patterns
- Rating consistency analysis
- Seller reputation indicators
    """)
    
    print("MODELS AVAILABLE:")
    print("-" * 70)
    print("""
1. Logistic Regression: Fast baseline model
2. Random Forest: Robust ensemble method
3. XGBoost: Gradient boosting with high accuracy
    """)
    
    print("PROJECT STRUCTURE:")
    print("-" * 70)
    print("""
fake-product-detection/
├── data/
│   ├── raw/          # Original dataset
│   └── processed/    # Preprocessed data
├── src/
│   ├── data_loader.py           # Data loading
│   ├── preprocessing.py         # Data cleaning
│   ├── feature_engineering.py   # Feature extraction
│   ├── model_training.py        # Model training
│   ├── model_evaluation.py      # Evaluation metrics
│   └── utils.py                 # Utility functions
├── models/           # Trained model artifacts
├── app/
│   ├── app.py       # Flask application
│   ├── templates/   # HTML templates
│   └── static/      # CSS and JavaScript
├── train_model.py   # Main training script
├── config.py        # Configuration
└── requirements.txt # Dependencies
    """)
    
    print("NEXT STEPS:")
    print("-" * 70)
    print("\n✓ Sample data generated successfully!")
    print("\nNow run:")
    print("  1. python train_model.py     (train the models)")
    print("  2. python app/app.app.py     (start the web app)")
    print("\n" + "="*70 + "\n")


if __name__ == "__main__":
    main()
