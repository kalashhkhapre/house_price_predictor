from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib
import os
import numpy as np
import pandas as pd

class ModelTrainer:
    """Train and manage multiple regression models"""
    
    def __init__(self):
        self.models = {}
        self.predictions = {}
        self.metrics = {}
        
    def train_linear_regression(self, X_train, y_train, model_name='linear_regression'):
        """Train Linear Regression model"""
        print(f"\nTraining {model_name}...")
        
        model = LinearRegression()
        model.fit(X_train, y_train)
        
        self.models[model_name] = model
        print(f"{model_name} training completed")
        
        return model
    
    def train_random_forest(self, X_train, y_train, model_name='random_forest',
                           n_estimators=100, max_depth=20, random_state=42):
        """Train Random Forest Regressor"""
        print(f"\nTraining {model_name}...")
        
        model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1
        )
        model.fit(X_train, y_train)
        
        self.models[model_name] = model
        print(f"{model_name} training completed")
        
        return model
    
    def train_xgboost(self, X_train, y_train, model_name='xgboost',
                     n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42):
        """Train XGBoost Regressor"""
        print(f"\nTraining {model_name}...")
        
        model = XGBRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=random_state,
            n_jobs=-1
        )
        model.fit(X_train, y_train)
        
        self.models[model_name] = model
        print(f"{model_name} training completed")
        
        return model
    
    def predict(self, model_name, X_test):
        """Make predictions using trained model"""
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found. Train it first.")
        
        predictions = self.models[model_name].predict(X_test)
        self.predictions[model_name] = predictions
        
        return predictions
    
    def evaluate(self, model_name, y_true, y_pred=None):
        """Evaluate model performance"""
        if y_pred is None:
            y_pred = self.predictions.get(model_name)
            
        if y_pred is None:
            raise ValueError(f"No predictions found for {model_name}")
        
        # Calculate metrics
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r2 = r2_score(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        
        self.metrics[model_name] = {
            'RMSE': rmse,
            'R2': r2,
            'MAE': mae,
            'MAPE': mape
        }
        
        print(f"\n{model_name} Metrics:")
        print(f"RMSE: {rmse:.2f}")
        print(f"R²: {r2:.4f}")
        print(f"MAE: {mae:.2f}")
        print(f"MAPE: {mape:.2f}%")
        
        return self.metrics[model_name]
    
    def save_model(self, model_name, filepath):
        """Save trained model to disk"""
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found")
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self.models[model_name], filepath)
        print(f"Model {model_name} saved to {filepath}")
    
    def load_model(self, model_name, filepath):
        """Load trained model from disk"""
        self.models[model_name] = joblib.load(filepath)
        print(f"Model {model_name} loaded from {filepath}")
        
        return self.models[model_name]
    
    def get_feature_importance(self, model_name, feature_names):
        """Get feature importance for tree-based models"""
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found")
        
        model = self.models[model_name]
        
        if hasattr(model, 'feature_importances_'):
            importance = model.feature_importances_
            feature_importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': importance
            }).sort_values('importance', ascending=False)
            
            return feature_importance_df
        else:
            print(f"Model {model_name} does not support feature importance")
            return None
