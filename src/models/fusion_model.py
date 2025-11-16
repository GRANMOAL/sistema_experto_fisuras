# src/models/fusion_model.py
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import StackingClassifier
import numpy as np

class FusionModel:
    def __init__(self):
        self.meta_model = None
    
    def train(self, image_probs, tabular_probs, y_train):
        """Entrenar meta-modelo que fusiona predicciones"""
        
        # Concatenar probabilidades de ambos modelos
        X_fusion = np.hstack([image_probs, tabular_probs])
        
        # Meta-clasificador simple
        self.meta_model = LogisticRegression(
            max_iter=1000,
            random_state=42,
            class_weight='balanced'
        )
        
        self.meta_model.fit(X_fusion, y_train)
        
        return self.meta_model
    
    def predict(self, image_probs, tabular_probs):
        """Predicción fusionada"""
        X_fusion = np.hstack([image_probs, tabular_probs])
        return self.meta_model.predict(X_fusion)
    
    def predict_proba(self, image_probs, tabular_probs):
        """Probabilidades fusionadas"""
        X_fusion = np.hstack([image_probs, tabular_probs])
        return self.meta_model.predict_proba(X_fusion)