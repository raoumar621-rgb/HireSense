import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
import pickle

class HiringPredictionModel:
    def __init__(self, model_type='random_forest'):
        self.model_type = model_type
        self.scaler = StandardScaler()
        
        if model_type == 'random_forest':
            self.model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42
            )
        else:
            self.model = LogisticRegression(
                random_state=42,
                max_iter=1000
            )
        
        self.feature_columns = None
        self.feature_importance = None
        self.is_trained = False
        
    def train(self, X, y):
        self.feature_columns = X.columns.tolist()
        
        X_scaled = self.scaler.fit_transform(X)
        
        self.model.fit(X_scaled, y)
        self.is_trained = True
        
        if self.model_type == 'random_forest':
            self.feature_importance = pd.DataFrame({
                'feature': self.feature_columns,
                'importance': self.model.feature_importances_
            }).sort_values('importance', ascending=False)
        else:
            importance = np.abs(self.model.coef_[0])
            self.feature_importance = pd.DataFrame({
                'feature': self.feature_columns,
                'importance': importance / importance.sum()
            }).sort_values('importance', ascending=False)
        
        return self
    
    def predict_proba(self, X):
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        X_scaled = self.scaler.transform(X)
        probabilities = self.model.predict_proba(X_scaled)
        return probabilities[:, 1]
    
    def predict(self, X, threshold=0.5):
        probabilities = self.predict_proba(X)
        return (probabilities >= threshold).astype(int)
    
    def evaluate(self, X, y_true, threshold=0.5):
        y_pred_proba = self.predict_proba(X)
        y_pred = (y_pred_proba >= threshold).astype(int)
        
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1_score': f1_score(y_true, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_true, y_pred_proba)
        }
        
        return metrics
    
    def get_feature_importance(self):
        return self.feature_importance
    
    def cross_validate(self, X, y, cv=5):
        X_scaled = self.scaler.fit_transform(X)
        scores = cross_val_score(self.model, X_scaled, y, cv=cv, scoring='roc_auc')
        return {
            'mean_score': scores.mean(),
            'std_score': scores.std(),
            'scores': scores
        }

def train_model(df, feature_columns, target_column='successful', model_type='random_forest', test_size=0.2):
    df_hired = df[df['hired'] == 1].copy()
    
    X = df_hired[feature_columns]
    y = df_hired[target_column]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    
    model = HiringPredictionModel(model_type=model_type)
    model.train(X_train, y_train)
    
    train_metrics = model.evaluate(X_train, y_train)
    test_metrics = model.evaluate(X_test, y_test)
    
    return {
        'model': model,
        'train_metrics': train_metrics,
        'test_metrics': test_metrics,
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test
    }

def predict_candidate_success(model, candidate_features):
    if isinstance(candidate_features, dict):
        candidate_features = pd.DataFrame([candidate_features])
    elif isinstance(candidate_features, pd.Series):
        candidate_features = pd.DataFrame([candidate_features])
    
    candidate_features = candidate_features[model.feature_columns]
    
    success_probability = model.predict_proba(candidate_features)[0]
    
    return {
        'success_probability': success_probability,
        'success_percentage': round(success_probability * 100, 2),
        'recommendation': 'Strong Hire' if success_probability >= 0.75 
                         else 'Hire' if success_probability >= 0.6
                         else 'Consider' if success_probability >= 0.45
                         else 'Do Not Hire'
    }
