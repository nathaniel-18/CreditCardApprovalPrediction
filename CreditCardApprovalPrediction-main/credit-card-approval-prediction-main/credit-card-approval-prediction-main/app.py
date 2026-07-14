import os
import json
import logging
from flask import Flask, render_template, request, jsonify, redirect, url_for, session
from dotenv import load_dotenv

# Import prediction functions
# (Using sys.path insertion if needed, but since app.py is in root, it can import src directly)
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from predict import predict_single, get_wml_client_and_config

# Load environment variables
load_dotenv()

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.secret_key = os.getenv('SECRET_KEY', 'default_secret_key_987654321')

# Utility: Load evaluation results safely
def load_evaluation_results():
    results_path = os.path.join('models', 'evaluation_results.json')
    if os.path.exists(results_path):
        try:
            with open(results_path, 'r') as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Error loading evaluation results: {e}")
    
    # Return placeholder results if file doesn't exist yet
    return {
        'best_model_name': 'Not Trained',
        'metrics': {
            'Logistic Regression': {'Accuracy': 0.0, 'Precision': 0.0, 'Recall': 0.0, 'F1-Score': 0.0, 'ROC-AUC': 0.0, 'CV-F1-Mean': 0.0, 'CV-F1-Std': 0.0},
            'Decision Tree': {'Accuracy': 0.0, 'Precision': 0.0, 'Recall': 0.0, 'F1-Score': 0.0, 'ROC-AUC': 0.0, 'CV-F1-Mean': 0.0, 'CV-F1-Std': 0.0},
            'Random Forest': {'Accuracy': 0.0, 'Precision': 0.0, 'Recall': 0.0, 'F1-Score': 0.0, 'ROC-AUC': 0.0, 'CV-F1-Mean': 0.0, 'CV-F1-Std': 0.0},
            'XGBoost': {'Accuracy': 0.0, 'Precision': 0.0, 'Recall': 0.0, 'F1-Score': 0.0, 'ROC-AUC': 0.0, 'CV-F1-Mean': 0.0, 'CV-F1-Std': 0.0}
        }
    }

# Web Routes
@app.route('/')
@app.route('/dashboard')
def dashboard():
    results = load_evaluation_results()
    
    # Check if WML cloud endpoint is actively configured
    wml_client, wml_config = get_wml_client_and_config()
    inference_mode = "Cloud (IBM Watson)" if (wml_client and wml_config) else "Local Engine"
    
    return render_template(
        'dashboard.html', 
        results=results, 
        inference_mode=inference_mode
    )

@app.route('/apply')
def apply():
    return render_template('apply.html')

@app.route('/submit-application', methods=['POST'])
def submit_application():
    try:
        # Collect form inputs
        form_data = {
            'Age': request.form.get('Age'),
            'Gender': request.form.get('Gender'),
            'Marital_Status': request.form.get('Marital_Status'),
            'Education_Level': request.form.get('Education_Level'),
            'Employment_Type': request.form.get('Employment_Type'),
            'Employment_Duration_Years': request.form.get('Employment_Duration_Years'),
            'Annual_Income': request.form.get('Annual_Income'),
            'Loan_Amount': request.form.get('Loan_Amount'),
            'Existing_Debt': request.form.get('Existing_Debt'),
            'Credit_Score': request.form.get('Credit_Score'),
            'Credit_History': request.form.get('Credit_History'),
            'Payment_History_Status': request.form.get('Payment_History_Status'),
            'Credit_Inquiries': request.form.get('Credit_Inquiries')
        }
        
        # Run prediction
        result = predict_single(form_data)
        logger.info(f"Processed application. Status: {result['status']}, Probability: {result['probability']}, Source: {result['inference_source']}")
        
        return render_template('result.html', result=result)
        
    except Exception as e:
        logger.error(f"Error submitting application: {e}", exc_info=True)
        return render_template('base.html', content=f"<div class='alert alert-danger'>An error occurred while scoring the application: {str(e)}</div>")

@app.route('/analytics')
def analytics():
    results = load_evaluation_results()
    return render_template('analytics.html', results=results)

@app.route('/api-docs')
def api_docs():
    return render_template('api_docs.html')

# REST API Endpoint
@app.route('/api/predict', methods=['POST'])
def api_predict():
    try:
        # Get JSON payload
        data = request.get_json(silent=True)
        if not data:
            return jsonify({'error': 'Invalid request: Content-Type must be application/json and contain valid JSON body'}), 400
            
        # Basic validation: ensure key fields are present
        required_fields = ['Age', 'Annual_Income', 'Loan_Amount', 'Credit_Score', 'Credit_History']
        missing_fields = [f for f in required_fields if f not in data]
        if missing_fields:
            return jsonify({'error': f'Missing required fields: {", ".join(missing_fields)}'}), 400
            
        # Execute prediction
        result = predict_single(data)
        
        return jsonify({
            'success': True,
            'status': result['status'],
            'probability': result['probability'],
            'confidence': result['confidence'],
            'explanations': result['explanations'],
            'inference_source': result['inference_source']
        })
        
    except Exception as e:
        logger.error(f"API scoring failure: {e}", exc_info=True)
        return jsonify({'success': False, 'error': f'Internal scoring failure: {str(e)}'}), 500

# Error Handlers
@app.errorhandler(404)
def not_found_error(error):
    if request.path.startswith('/api/'):
        return jsonify({'error': 'API Endpoint not found'}), 404
    return render_template('base.html'), 404

@app.errorhandler(500)
def internal_error(error):
    if request.path.startswith('/api/'):
        return jsonify({'error': 'Internal server error'}), 500
    return render_template('base.html'), 500

if __name__ == '__main__':
    # Log startup details
    wml_client, wml_config = get_wml_client_and_config()
    if wml_client and wml_config:
        logger.info(f"App initialized with active Cloud WML Endpoint for deployment Space: {wml_config['space_id']}")
    else:
        logger.info("App initialized. Cloud WML configuration missing or incomplete; running in Local Inference mode.")
        
    port = int(os.getenv('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
