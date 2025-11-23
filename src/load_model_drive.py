# src/load_model_drive.py
"""
Module to load models from Google Drive for Credit Card Fraud Detection
"""

import joblib
import json
import pandas as pd
import numpy as np
import os

def load_models_from_drive(drive_path='/content/drive/MyDrive/ML_project/models'):
    """
    Load trained models from Google Drive
    
    Args:
        drive_path (str): Path to models directory in Google Drive
    
    Returns:
        dict: Dictionary containing models, scaler, metadata, and features
    """
    try:
        # Check if we're in Google Colab environment
        try:
            from google.colab import drive
            # Mount Google Drive if not already mounted
            if not os.path.exists('/content/drive'):
                drive.mount('/content/drive')
                print("✅ Google Drive mounted successfully!")
        except ImportError:
            print("⚠️  Not in Google Colab environment")
        except Exception as e:
            print(f"⚠️  Drive mount issue: {e}")
        
        print(f"📁 Loading models from: {drive_path}")
        
        # Check if path exists
        if not os.path.exists(drive_path):
            print(f"❌ Path not found: {drive_path}")
            print("Please check if:")
            print("1. Google Drive is properly mounted")
            print("2. Models are saved in the correct location")
            print("3. Path is correct")
            return None
        
        # List available files
        files = os.listdir(drive_path)
        print(f"📄 Found {len(files)} files in models directory:")
        for file in files:
            file_path = f"{drive_path}/{file}"
            file_size = os.path.getsize(file_path) / (1024 * 1024)  # Size in MB
            print(f"   - {file} ({file_size:.2f} MB)")
        
        # Load models
        rf_model = joblib.load(f'{drive_path}/random_forest_model.pkl')
        lr_model = joblib.load(f'{drive_path}/logistic_regression_model.pkl')
        scaler = joblib.load(f'{drive_path}/scaler.pkl')
        
        # Load metadata
        with open(f'{drive_path}/model_metadata.json', 'r') as f:
            metadata = json.load(f)
            
        # Load feature names
        with open(f'{drive_path}/feature_names.json', 'r') as f:
            features = json.load(f)
        
        print("✅ All models loaded successfully from Google Drive!")
        
        return {
            'random_forest': rf_model,
            'logistic_regression': lr_model,
            'scaler': scaler,
            'metadata': metadata,
            'features': features
        }
        
    except FileNotFoundError as e:
        print(f"❌ File not found: {e}")
        print("Please make sure all model files exist in Google Drive")
        return None
    except Exception as e:
        print(f"❌ Error loading models: {e}")
        return None

def predict_fraud(model_artifacts, transaction_data):
    """
    Predict fraud probability for new transaction data
    
    Args:
        model_artifacts: Loaded models dictionary
        transaction_data: New transaction data to predict
    
    Returns:
        dict: Prediction results from both models
    """
    # Extract components
    rf_model = model_artifacts['random_forest']
    lr_model = model_artifacts['logistic_regression']
    scaler = model_artifacts['scaler']
    metadata = model_artifacts['metadata']
    features = model_artifacts['features']
    
    print(f"📊 Making predictions on {len(transaction_data)} samples...")
    
    # Convert to DataFrame if needed and ensure correct columns
    if not isinstance(transaction_data, pd.DataFrame):
        transaction_df = pd.DataFrame(transaction_data, columns=features['columns'])
    else:
        transaction_df = transaction_data
    
    # Scale the features
    transaction_scaled = scaler.transform(transaction_df)
    
    # Get probabilities
    rf_proba = rf_model.predict_proba(transaction_scaled)[:, 1]
    lr_proba = lr_model.predict_proba(transaction_scaled)[:, 1]
    
    # Apply optimal thresholds
    rf_threshold = metadata['performance_metrics']['random_forest']['optimal_threshold']
    lr_threshold = metadata['performance_metrics']['logistic_regression']['optimal_threshold']
    
    rf_pred = (rf_proba >= rf_threshold).astype(int)
    lr_pred = (lr_proba >= lr_threshold).astype(int)
    
    results = {
        'random_forest': {
            'predictions': rf_pred,
            'probabilities': rf_proba,
            'threshold': rf_threshold
        },
        'logistic_regression': {
            'predictions': lr_pred,
            'probabilities': lr_proba,
            'threshold': lr_threshold
        },
        'feature_names': features['columns']
    }
    
    print("✅ Predictions completed successfully!")
    return results

def get_model_performance(drive_path='/content/drive/MyDrive/ML_project/models'):
    """
    Get performance metrics of saved models
    
    Returns:
        dict: Performance metrics for both models
    """
    models = load_models_from_drive(drive_path)
    if not models:
        return None
    
    metadata = models['metadata']
    
    print("📈 MODEL PERFORMANCE SUMMARY")
    print("=" * 50)
    
    rf_metrics = metadata['performance_metrics']['random_forest']
    lr_metrics = metadata['performance_metrics']['logistic_regression']
    
    print("Random Forest:")
    print(f"  Precision: {rf_metrics['precision']:.4f}")
    print(f"  Recall:    {rf_metrics['recall']:.4f}")
    print(f"  F1-Score:  {rf_metrics['f1_score']:.4f}")
    print(f"  AUC-ROC:   {rf_metrics['auc_roc']:.4f}")
    print(f"  Threshold: {rf_metrics['optimal_threshold']:.4f}")
    
    print("\nLogistic Regression:")
    print(f"  Precision: {lr_metrics['precision']:.4f}")
    print(f"  Recall:    {lr_metrics['recall']:.4f}")
    print(f"  F1-Score:  {lr_metrics['f1_score']:.4f}")
    print(f"  AUC-ROC:   {lr_metrics['auc_roc']:.4f}")
    print(f"  Threshold: {lr_metrics['optimal_threshold']:.4f}")
    
    return {
        'random_forest': rf_metrics,
        'logistic_regression': lr_metrics
    }

# Example usage and testing
if __name__ == "__main__":
    print("Testing Google Drive model loading...")
    print("=" * 50)
    
    # Test loading models
    models = load_models_from_drive()
    
    if models:
        print("\n✅ Model loading test PASSED!")
        
        # Show model info
        metadata = models['metadata']
        print(f"\n📅 Model trained on: {metadata['timestamp']}")
        print(f"📊 Dataset info: {metadata['dataset_info']['total_samples']} samples")
        print(f"🎯 Fraud rate: {metadata['dataset_info']['fraud_percentage']:.2f}%")
        
        # Show performance
        get_model_performance()
        
        # Test prediction with sample data
        print("\n🧪 Testing predictions with sample data...")
        feature_columns = models['features']['columns']
        sample_data = np.random.randn(3, len(feature_columns))
        
        predictions = predict_fraud(models, sample_data)
        if predictions:
            print("Sample predictions:")
            print(f"RF: {predictions['random_forest']['predictions']}")
            print(f"LR: {predictions['logistic_regression']['predictions']}")
    
    else:
        print("\n❌ Model loading test FAILED!")
        print("Please check:")
        print("1. Google Drive is mounted")
        print("2. Models are saved in drive/MyDrive/ML_project/models/")
        print("3. All required files exist")