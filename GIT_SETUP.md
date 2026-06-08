# 🚀 GitHub Setup Guide

## Step 1: Install Git
Download and install Git for Windows: https://git-scm.com/download/win

## Step 2: Configure Git (First Time Only)
```bash
git config --global user.name "Your Name"
git config --global user.email "your.email@example.com"
```

## Step 3: Initialize Repository Locally
```bash
cd "c:\Users\roysh\OneDrive\Desktop\fake product"
git init
```

## Step 4: Create Commits (In Order)

### Commit 1: Project Setup & Configuration
```bash
git add config.py setup.py requirements.txt .gitignore
git commit -m "Initial project setup with configuration, dependencies and setup script"
```

### Commit 2: Core ML Pipeline - Data Loading
```bash
git add src/data_loader.py
git commit -m "Add data loader module for sample data generation and dataset splitting"
```

### Commit 3: Core ML Pipeline - Preprocessing
```bash
git add src/preprocessing.py
git commit -m "Add data preprocessing module with encoding, scaling and outlier removal"
```

### Commit 4: Core ML Pipeline - Feature Engineering
```bash
git add src/feature_engineering.py
git commit -m "Add feature engineering module with 23 engineered features (text, sentiment, price, rating, seller)"
```

### Commit 5: Core ML Pipeline - Model Training
```bash
git add src/model_training.py
git commit -m "Add model training module for Logistic Regression, Random Forest and XGBoost"
```

### Commit 6: Core ML Pipeline - Model Evaluation
```bash
git add src/model_evaluation.py
git commit -m "Add model evaluation module with metrics, cross-validation and visualization"
```

### Commit 7: Utilities & Helpers
```bash
git add src/utils.py src/__init__.py
git commit -m "Add utility functions for prediction explanations and risk assessment"
```

### Commit 8: Training Orchestration
```bash
git add train_model.py
git commit -m "Add main training pipeline orchestrating data load, preprocessing, feature engineering and model training"
```

### Commit 9: Exploratory Notebooks
```bash
git add quickstart.py explore_data.py notebooks/
git commit -m "Add exploratory notebooks and quickstart scripts for testing"
```

### Commit 10: Flask Web Application
```bash
git add app/app.py
git commit -m "Add Flask REST API with 5 endpoints for predictions (single, batch, model-info, health)"
```

### Commit 11: Web UI - Frontend
```bash
git add app/templates/index.html app/static/style.css app/static/script.js
git commit -m "Add web interface with responsive design, tabs for single/batch predictions, and feature importance visualization"
```

### Commit 12: Documentation
```bash
git add README.md GETTING_STARTED.md
git commit -m "Add comprehensive documentation and getting started guide"
```

### Commit 13: Model Artifacts & Data
```bash
git add models/feature_metadata.json data/raw/products.csv evaluation_report.png
git commit -m "Add trained model metadata, sample dataset and evaluation report"
```

## Step 5: Create GitHub Repository

1. Go to https://github.com/new
2. Repository name: **fake-product-detector**
3. Description: "ML-powered fake product detection system with Flask web interface"
4. Add .gitignore: Python
5. Add LICENSE: MIT (optional)
6. Create repository

## Step 6: Connect & Push

```bash
cd "c:\Users\roysh\OneDrive\Desktop\fake product"
git remote add origin https://github.com/YOUR_USERNAME/fake-product-detector.git
git branch -M main
git push -u origin main
```

Replace `YOUR_USERNAME` with your actual GitHub username.

## Step 7: Verify

Visit: https://github.com/YOUR_USERNAME/fake-product-detector

---

## 📋 Commit Summary

| # | Commit | Type |
|---|--------|------|
| 1 | Project Setup | Infrastructure |
| 2 | Data Loading | ML Pipeline |
| 3 | Preprocessing | ML Pipeline |
| 4 | Feature Engineering | ML Pipeline |
| 5 | Model Training | ML Pipeline |
| 6 | Model Evaluation | ML Pipeline |
| 7 | Utilities | ML Pipeline |
| 8 | Training Script | ML Pipeline |
| 9 | Notebooks | Development |
| 10 | Flask API | Web Backend |
| 11 | Web UI | Web Frontend |
| 12 | Documentation | Docs |
| 13 | Artifacts | Assets |

**Total: 13 commits, organized by function**
