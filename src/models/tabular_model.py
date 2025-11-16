# src/models/tabular_model.py
import xgboost as xgb
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

class TabularModel:
    def __init__(self):
        self.model = None
        self.best_params = None
    
    def train(self, X_train, y_train):
        """Entrenar XGBoost con GridSearch"""
        
        # Grid de hiperparámetros
        param_grid = {
            'max_depth': [3, 5, 7],
            'learning_rate': [0.01, 0.1, 0.3],
            'n_estimators': [100, 200, 300],
            'min_child_weight': [1, 3, 5],
            'subsample': [0.8, 1.0],
            'colsample_bytree': [0.8, 1.0],
            'gamma': [0, 0.1, 0.2]
        }
        
        xgb_model = xgb.XGBClassifier(
            objective='binary:logistic',
            random_state=42,
            eval_metric='logloss'
        )
        
        # GridSearch con validación cruzada estratificada
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        
        grid_search = GridSearchCV(
            xgb_model,
            param_grid,
            cv=cv,
            scoring='f1_weighted',
            n_jobs=-1,
            verbose=2
        )
        
        grid_search.fit(X_train, y_train)
        
        self.model = grid_search.best_estimator_
        self.best_params = grid_search.best_params_
        
        print(f"Mejores parámetros: {self.best_params}")
        print(f"Mejor score CV: {grid_search.best_score_:.4f}")
        
        return self.model
    
    def predict_proba(self, X):
        """Predicción con probabilidades"""
        return self.model.predict_proba(X)
    
    def get_feature_importance(self):
        """Obtener importancia de features"""
        return self.model.feature_importances_