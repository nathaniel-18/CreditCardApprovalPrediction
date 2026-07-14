# CredAI Pulse: Automated Credit Card Approval Prediction System

CredAI Pulse is an end-to-end machine learning system designed to automate credit card application screening. The application trains four distinct classification models, selects the best-performing model based on F1-Score, saves the optimal preprocessing pipeline, provides an interactive Flask dashboard, and supports cloud deployment to **IBM Watson Machine Learning (WML)** for scalable cloud inference.

---

## 📂 Project Structure

```text
credit-card-approval-prediction/
│
├── data/                         # Dataset directory
│   ├── credit_card_data.csv      # Generated credit application data
│
├── models/                       # Serialized models and configurations
│   ├── credit_preprocessor.pkl   # Unified preprocessor (scaler & encoders)
│   ├── best_model.pkl            # Selected optimal classifier
│   └── evaluation_results.json   # Model evaluation comparison JSON
│
├── static/                       # Static web resources
│   ├── css/
│   │   └── styles.css            # Premium glassmorphic styles
│   ├── js/
│   │   └── main.js               # Form validations & API sandbox AJAX
│   └── images/                   # Generated evaluation plots
│       ├── class_distribution.png
│       ├── correlation_heatmap.png
│       ├── feature_importance.png
│       ├── confusion_matrices.png
│       └── roc_curves.png
│
├── templates/                    # Jinja2 Flask web page templates
│   ├── base.html                 # Layout outline (navbar, footer)
│   ├── dashboard.html            # Main system overview dashboard
│   ├── apply.html                # Multi-field eligibility checker form
│   ├── result.html               # Real-time scoring result with probability gauge
│   └── api_docs.html             # Developer API document details
│
├── src/                          # Backend source modules
│   ├── data_generator.py         # Generates synthetic data
│   ├── preprocess.py             # Feature scaling, encoding, and engineering
│   ├── train.py                  # Model training, comparison, & plot generator
│   ├── wml_deploy.py             # Deployment to IBM Watson Machine Learning
│   └── predict.py                # Local / Cloud prediction router and describer
│
├── .env                          # Configuration variables (e.g. WML API keys)
├── .env.example                  # Template config variables
├── app.py                        # Web app entrypoint (Flask server)
├── requirements.txt              # Required dependencies
└── README.md                     # Documentation
```

---

## 🛠️ Installation & Setup

### 1. Prerequisites
- **Python 3.10+**
- **pip** (Python package installer)

### 2. Install Dependencies
Run the command below to install necessary libraries including Flask, Pandas, NumPy, Scikit-Learn, XGBoost, Matplotlib, Seaborn, and the IBM WML SDK:
```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables
Copy `.env.example` to `.env` and fill in credentials if utilizing IBM Watson Machine Learning:
```bash
cp .env.example .env
```
*Note: If no IBM Watson ML credentials are supplied, the application will **automatically fall back to local model inference**.*

---

## 🚀 Execution Steps

### Step 1: Generate Synthetic Dataset
Generate a realistic credit card application dataset (2500 samples):
```bash
python src/data_generator.py
```

### Step 2: Run Training Pipeline
Perform data preprocessing, train the classifiers (Logistic Regression, Decision Tree, Random Forest, XGBoost), select the best model, and generate evaluation plots:
```bash
python src/train.py
```

### Step 3: Deploy to IBM Watson Machine Learning (Optional)
Ensure you have configured `WML_APIKEY`, `WML_URL`, and `WML_SPACE_ID` in your `.env` file, then run:
```bash
python src/wml_deploy.py
```

### Step 4: Run Flask Web Server
Start the local server:
```bash
python app.py
```
Open a browser and navigate to `http://127.0.0.1:5000/`.

---

## 📊 Models Trained

1. **Logistic Regression**: Linear baseline classifier.
2. **Decision Tree**: Simple tree structure mapping feature thresholds.
3. **Random Forest**: Reliable bagging ensemble reducing variance.
4. **XGBoost**: Gradient boosting classifier representing state-of-the-art predictive performance.

---

## 🔌 REST API Documentation

### Endpoint
- **URL**: `/api/predict`
- **Method**: `POST`
- **Headers**: `Content-Type: application/json`

### Sample Request
```json
{
  "Age": 32,
  "Gender": "Male",
  "Marital_Status": "Married",
  "Education_Level": "Graduate",
  "Employment_Type": "Salaried",
  "Employment_Duration_Years": 5.0,
  "Annual_Income": 85000.0,
  "Loan_Amount": 15000.0,
  "Existing_Debt": 2000.0,
  "Credit_Score": 750,
  "Credit_History": 1,
  "Payment_History_Status": "On-time",
  "Credit_Inquiries": 0
}
```

### Sample Response
```json
{
  "success": true,
  "status": "Approved",
  "probability": 0.942,
  "confidence": "High",
  "explanations": [
    "Superb credit score (above 750) indicating outstanding creditworthiness.",
    "Established positive credit history with no defaults.",
    "Very low Debt-to-Income ratio, leaving substantial margin for loan servicing.",
    "Stable employment history (5.0 years)."
  ],
  "inference_source": "Local Engine"
}
```

---

## 🔒 Security & Validation
- **Secure Configuration**: Environment parameters are managed via a `.env` file.
- **Form Validation**: Checks inputs on the client-side (via Javascript constraints) and enforces parameter boundaries on the server-side to prevent memory errors or overflow parameters.
- **Error Safety**: Fully handles exceptions during local model loading, preprocessing, API communication, and WML cloud inference.
