from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import pandas as pd
import os
import pickle

def split_data(X, y, test_size=0.2, random_state=42):
    """
    Splits the data into training and testing sets.
    """
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
    return X_train, X_test, y_train, y_test

def train_model(X_train, y_train):
    """
    Trains a RandomForestClassifier model.
    """
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_test, y_test):
    """
    Evaluates the model and returns a summary of performance.
    """
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    conf_matrix = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred)
    
    return accuracy, conf_matrix, report

def save_model_performance(accuracy, conf_matrix, report, feature_importance, filename="outputs/model_performance.txt"):
    """
    Saves model performance metrics and feature importance into a text file.
    """
    # Ensure directory exists
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    
    with open(filename, 'w') as f:
        f.write("--- Spotlizer: Model Performance Report ---\n\n")
        f.write(f"Accuracy Score: {accuracy:.4f}\n\n")
        f.write("Confusion Matrix:\n")
        f.write(str(conf_matrix) + "\n\n")
        f.write("Classification Report:\n")
        f.write(report + "\n\n")
        f.write("Feature Importance Rankings:\n")
        for feature, importance in feature_importance.items():
            f.write(f"{feature}: {importance:.4f}\n")
            
    print(f"Model performance summary saved to: {filename}")

def get_feature_importance(model, feature_names):
    """
    Extracts feature importance from a trained model.
    """
    importances = model.feature_importances_
    importance_dict = dict(zip(feature_names, importances))
    # Sort by importance
    return dict(sorted(importance_dict.items(), key=lambda item: item[1], reverse=True))

def perform_modeling(X, y):
    """
    Main orchestration function for model training and evaluation.
    """
    print("\n--- 4. Building ML Model ---")
    
    # 1. Split data
    X_train, X_test, y_train, y_test = split_data(X, y)
    print(f"Training Data: {X_train.shape}, Testing Data: {X_test.shape}")
    
    # 2. Train model
    model = train_model(X_train, y_train)
    print("RandomForestClassifier trained successfully!")
    
    # 3. Evaluate model
    accuracy, conf_matrix, report = evaluate_model(model, X_test, y_test)
    print(f"\nAccuracy: {accuracy:.4f}")
    print("\nConfusion Matrix:")
    print(conf_matrix)
    print("\nClassification Report:")
    print(report)
    
    # 4. Feature Importance
    importance = get_feature_importance(model, X.columns)
    print("\nTop 5 Feature Importances:")
    for feature, imp in list(importance.items())[:5]:
        print(f"{feature}: {imp:.4f}")
    
    # 5. Save results
    save_model_performance(accuracy, conf_matrix, report, importance)
    
    # 6. Save model using pickle
    with open("saved_model.pkl", "wb") as f:
        pickle.dump(model, f)
    print("Model saved to saved_model.pkl")
    
    return model
