# src/preprocessing/tabular_preprocessing.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

class TabularPreprocessor:
    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()
        
    def create_features(self, df):
        """Crear features derivadas"""
        # Features de interacción
        df['aspect_ratio'] = df['length_mm'] / (df['width_mm'] + 1e-6)
        df['crack_volume'] = df['length_mm'] * df['width_mm'] * df['depth_pct_of_thickness']
        df['severity_score'] = (df['width_mm'] * df['depth_pct_of_thickness']) / 100
        
        # Features booleanas como numéricas
        bool_cols = ['reinforcement_present', 'visible_rebar_corrosion', 
                     'staining_present', 'spalling_present']
        for col in bool_cols:
            df[col] = df[col].astype(int)
        
        # Binning de variables continuas
        df['age_category'] = pd.cut(df['age_years'], bins=[0, 10, 30, 50, 100], 
                                     labels=['new', 'moderate', 'old', 'very_old'])
        
        return df
    
    def encode_categorical(self, df, fit=True):
        """Codificar variables categóricas"""
        cat_cols = ['surface_type', 'material', 'location_context', 
                    'pattern', 'load_condition', 'moisture_level']
        
        for col in cat_cols:
            if fit:
                self.label_encoders[col] = LabelEncoder()
                df[col + '_encoded'] = self.label_encoders[col].fit_transform(df[col].astype(str))
            else:
                df[col + '_encoded'] = self.label_encoders[col].transform(df[col].astype(str))
        
        return df
    
    def handle_environmental_factors(self, df):
        """One-hot encoding de factores ambientales"""
        # Separar factores ambientales múltiples
        environmental_dummies = df['environmental_factors'].str.get_dummies(sep='; ')
        return pd.concat([df, environmental_dummies], axis=1)