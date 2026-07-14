import os
import json
import joblib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Headless mode for matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    roc_auc_score, confusion_matrix, roc_curve
)

from preprocess import CreditPreprocessor

def train_and_evaluate():
    # 1. Create directories
    os.makedirs('models', exist_ok=True)
    os.makedirs(os.path.join('static', 'images'), exist_ok=True)
    
    # 2. Load dataset
    data_path = os.path.join('data', 'credit_card_data.csv')
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}. Please run src/data_generator.py first.")
        
    df = pd.read_csv(data_path)
    
    # 3. Create Class Distribution plot
    plt.figure(figsize=(6, 4))
    sns.countplot(x='Approved', data=df, palette='Set2')
    plt.title('Credit Card Application Approval Distribution')
    plt.xlabel('Approved (0 = Rejected, 1 = Approved)')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig(os.path.join('static', 'images', 'class_distribution.png'))
    plt.close()
    
    # 4. Prepare data for modeling
    X = df.drop(columns=['Applicant_ID', 'Approved'])
    y = df['Approved']
    
    # Train-test split (80-20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    
    # Fit & Transform Preprocessor
    preprocessor = CreditPreprocessor()
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    
    # Save Preprocessor components
    preprocessor.save(os.path.join('models', 'credit'))
    
    # 5. Create Correlation Heatmap of processed numeric features
    plt.figure(figsize=(10, 8))
    # Select columns that are actual numerical values
    numerical_features = [c for c in preprocessor.numerical_cols if c in X_train_processed.columns]
    corr = X_train_processed[numerical_features].corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
    plt.title('Correlation Matrix of Numerical Features')
    plt.tight_layout()
    plt.savefig(os.path.join('static', 'images', 'correlation_heatmap.png'))
    plt.close()
    
    # 6. Initialize Models
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Decision Tree': DecisionTreeClassifier(max_depth=6, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42, n_jobs=-1)
    }
    
    # Evaluation results container
    results = {}
    
    # Plotting setup for Confusion Matrices and ROC Curves
    fig_cm, axes_cm = plt.subplots(2, 2, figsize=(10, 8))
    axes_cm = axes_cm.ravel()
    
    plt.figure(figsize=(8, 6)) # Setup for ROC
    
    # Setup Stratified K-Fold for Cross-Validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    best_f1 = 0.0
    best_model_name = None
    best_model_obj = None
    
    for idx, (name, model) in enumerate(models.items()):
        # Fit model
        model.fit(X_train_processed, y_train)
        
        # Predictions
        y_pred = model.predict(X_test_processed)
        y_prob = model.predict_proba(X_test_processed)[:, 1] if hasattr(model, 'predict_proba') else y_pred
        
        # Calculate test metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)
        
        # Perform 5-Fold Cross-Validation
        cv_scores = cross_val_score(model, X_train_processed, y_train, cv=cv, scoring='f1')
        cv_mean = cv_scores.mean()
        cv_std = cv_scores.std()
        
        results[name] = {
            'Accuracy': float(acc),
            'Precision': float(prec),
            'Recall': float(rec),
            'F1-Score': float(f1),
            'ROC-AUC': float(auc),
            'CV-F1-Mean': float(cv_mean),
            'CV-F1-Std': float(cv_std)
        }
        
        # Track Best Model
        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name
            best_model_obj = model
            
        # Plot Confusion Matrix for this model
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes_cm[idx], cbar=False)
        axes_cm[idx].set_title(f"{name}\nAccuracy: {acc:.3f} | F1: {f1:.3f}")
        axes_cm[idx].set_xlabel('Predicted Label')
        axes_cm[idx].set_ylabel('True Label')
        
        # Plot ROC Curve for this model
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")
        
    # Save Confusion Matrices plot
    fig_cm.suptitle('Confusion Matrices Comparison', fontsize=16)
    fig_cm.tight_layout()
    fig_cm.savefig(os.path.join('static', 'images', 'confusion_matrices.png'))
    plt.close(fig_cm)
    
    # Save ROC Curves plot
    plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curves')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join('static', 'images', 'roc_curves.png'))
    plt.close()
    
    # 7. Generate Feature Importance Plot for Random Forest & XGBoost
    fig_fi, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Random Forest Feature Importance
    rf_model = models['Random Forest']
    importances_rf = rf_model.feature_importances_
    indices_rf = np.argsort(importances_rf)[::-1][:10]  # Top 10
    sns.barplot(
        x=importances_rf[indices_rf], 
        y=X_train_processed.columns[indices_rf], 
        ax=ax1, 
        palette='viridis'
    )
    ax1.set_title('Top 10 Feature Importances - Random Forest')
    ax1.set_xlabel('Relative Importance')
    
    # XGBoost Feature Importance
    xgb_model = models['XGBoost']
    importances_xgb = xgb_model.feature_importances_
    indices_xgb = np.argsort(importances_xgb)[::-1][:10]  # Top 10
    sns.barplot(
        x=importances_xgb[indices_xgb], 
        y=X_train_processed.columns[indices_xgb], 
        ax=ax2, 
        palette='plasma'
    )
    ax2.set_title('Top 10 Feature Importances - XGBoost')
    ax2.set_xlabel('Relative Importance')
    
    fig_fi.tight_layout()
    fig_fi.savefig(os.path.join('static', 'images', 'feature_importance.png'))
    plt.close(fig_fi)
    
    # 8. Save Best Model
    best_model_path = os.path.join('models', 'best_model.pkl')
    joblib.dump(best_model_obj, best_model_path)
    
    # 9. Save Evaluation Metrics and Model Summary
    summary = {
        'best_model_name': best_model_name,
        'metrics': results,
        'feature_names': list(X_train_processed.columns)
    }
    
    summary_path = os.path.join('models', 'evaluation_results.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=4)
        
    print("\n--- Model Training Completed ---")
    print(f"Best Model Selected: {best_model_name} with F1-Score: {best_f1:.4f}")
    for name, metrics in results.items():
        print(f"\nModel: {name}")
        print(f"  Accuracy:  {metrics['Accuracy']:.4f}")
        print(f"  Precision: {metrics['Precision']:.4f}")
        print(f"  Recall:    {metrics['Recall']:.4f}")
        print(f"  F1-Score:  {metrics['F1-Score']:.4f}")
        print(f"  ROC-AUC:   {metrics['ROC-AUC']:.4f}")
        print(f"  CV F1:     {metrics['CV-F1-Mean']:.4f} (+/- {metrics['CV-F1-Std']:.4f})")
        
    return best_model_name

if __name__ == '__main__':
    train_and_evaluate()
