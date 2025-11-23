# Credit Card Fraud Detection using Machine Learning

## Project Overview
This project implements machine learning models to detect credit card fraud transactions. We compare Random Forest and Logistic Regression algorithms to identify fraudulent activities with high precision and recall. The models are optimized using hyperparameter tuning and threshold optimization to achieve balanced performance.

## 🎯 Models Performance
| Model | Precision | Recall | F1-Score | AUC-ROC | Optimal Threshold |
|-------|-----------|--------|----------|---------|-------------------|
| Random Forest | 0.8679 | 0.9324 | 0.8990 | 0.9900 | 0.310 |
| Logistic Regression | 0.8654 | 0.9122 | 0.8882 | 0.9847 | 0.840 |

## 🔍 Performance Analysis
- **Random Forest**: Best overall performance with 89.90% F1-score and excellent AUC-ROC
- **Logistic Regression**: Strong performance with 88.82% F1-score and high precision
- **Both models** exceed 85% F1-score target, making them suitable for production use
- **Threshold Optimization**: Significant improvement achieved through custom threshold tuning

## Usage

### 🚀 Training Models (Generates new models in Google Drive)
```bash
python main.py





# Loading Pre-trained Models from Google Drive
from src.load_model_drive import load_models_from_drive, predict_fraud

# Load models from Google Drive
models = load_models_from_drive()

# Make predictions on new transaction data
sample_data = [...]  # Your transaction data
predictions = predict_fraud(models, sample_data)

print(f"Random Forest: {predictions['random_forest']['predictions']}")
print(f"Logistic Regression: {predictions['logistic_regression']['predictions']}")





#Check Model Performance
from src.load_model_drive import get_model_performance

# View performance metrics
performance = get_model_performance()






#Step 1: First Time Setup (Run in PowerShell)
# Clone your project
git clone https://github.com/HLUSN/credit-card-fraud-detection-ML.git
cd credit-card-fraud-detection-ML

# Install requirements
pip install -r requirements.txt

# Train models (this will save them to Google Drive)
python main.py





#Step 2: Later Use - Making Predictions (Run in Google Colab)
# Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

# Navigate to your project
import sys
sys.path.append('/content/drive/MyDrive/credit-card-fraud-detection-ML')

# Use the trained models
from src.load_model_drive import load_models_from_drive, predict_fraud

models = load_models_from_drive()
# ... make predictions






#1. For Making Predictions on New Transactions
from src.load_model_drive import load_models_from_drive, predict_fraud

# Load models from Google Drive
models = load_models_from_drive()

# Example: New transaction data (replace with your actual data)
# Shape should be (number_of_transactions, 30_features)
new_transactions = [
    [0.5, -1.2, 0.8, 2.1, -0.3, 0.7, -1.5, 0.9, -0.6, 1.2,
     0.3, -0.8, 1.1, -0.4, 0.6, -1.3, 0.4, -0.9, 1.3, -0.2,
     0.8, -1.1, 0.5, -0.7, 1.4, -0.1, 0.9, -1.0, 100.0, 25.0]  # 30 features
]

predictions = predict_fraud(models, new_transactions)

print(f"Random Forest Prediction: {predictions['random_forest']['predictions']}")
print(f"Logistic Regression Prediction: {predictions['logistic_regression']['predictions']}")
print(f"Fraud Probability (RF): {predictions['random_forest']['probabilities']}")
print(f"Fraud Probability (LR): {predictions['logistic_regression']['probabilities']}")






#2. In a Real-time Fraud Detection System
from src.load_model_drive import load_models_from_drive, predict_fraud
import pandas as pd

class FraudDetector:
    def __init__(self):
        self.models = load_models_from_drive()
    
    def check_transaction(self, transaction_data):
        """Check if a transaction is fraudulent"""
        predictions = predict_fraud(self.models, [transaction_data])
        
        rf_pred = predictions['random_forest']['predictions'][0]
        lr_pred = predictions['logistic_regression']['predictions'][0]
        rf_prob = predictions['random_forest']['probabilities'][0]
        
        return {
            'is_fraud_rf': bool(rf_pred),
            'is_fraud_lr': bool(lr_pred),
            'fraud_probability': rf_prob,
            'final_decision': bool(rf_pred)  # Use Random Forest as primary
        }

# Usage
detector = FraudDetector()
result = detector.check_transaction(new_transaction_data)
print(f"Fraud detected: {result['final_decision']}")
print(f"Confidence: {result['fraud_probability']:.2%}")








#3. For Batch Processing Multiple Transactions
from src.load_model_drive import load_models_from_drive, predict_fraud
import pandas as pd

# Load multiple transactions from CSV
transactions_df = pd.read_csv('new_transactions.csv')

# Load models
models = load_models_from_drive()

# Make predictions
predictions = predict_fraud(models, transactions_df)

# Add predictions to dataframe
transactions_df['fraud_prediction_rf'] = predictions['random_forest']['predictions']
transactions_df['fraud_prediction_lr'] = predictions['logistic_regression']['predictions']
transactions_df['fraud_probability_rf'] = predictions['random_forest']['probabilities']

# Save results
transactions_df.to_csv('transactions_with_predictions.csv', index=False)
print(f"Processed {len(transactions_df)} transactions")









#4. In a Web Application (Flask/FastAPI)
from flask import Flask, request, jsonify
from src.load_model_drive import load_models_from_drive, predict_fraud

app = Flask(__name__)
models = load_models_from_drive()

@app.route('/predict-fraud', methods=['POST'])
def predict_fraud_endpoint():
    data = request.json
    transactions = data['transactions']
    
    predictions = predict_fraud(models, transactions)
    
    return jsonify({
        'predictions': {
            'random_forest': predictions['random_forest']['predictions'].tolist(),
            'logistic_regression': predictions['logistic_regression']['predictions'].tolist(),
            'probabilities_rf': predictions['random_forest']['probabilities'].tolist()
        }
    })

if __name__ == '__main__':
    app.run(debug=True)









#5. For Model Evaluation and Testing
from src.load_model_drive import load_models_from_drive, predict_fraud
import numpy as np

# Test the models with sample data
models = load_models_from_drive()

# Generate test data with same structure as your training data
test_samples = np.random.randn(10, 30)  # 10 transactions, 30 features

predictions = predict_fraud(models, test_samples)

for i in range(len(test_samples)):
    print(f"Transaction {i+1}:")
    print(f"  RF: {predictions['random_forest']['predictions'][i]} (prob: {predictions['random_forest']['probabilities'][i]:.3f})")
    print(f"  LR: {predictions['logistic_regression']['predictions'][i]} (prob: {predictions['logistic_regression']['probabilities'][i]:.3f})")