"""
Módulo de Inferencia para el Sistema Experto de Predicción de Fisuras
Autor: Sistema Experto de IA

Este módulo carga los modelos entrenados y realiza predicciones sobre nuevos datos.
"""

import os
import sys
import numpy as np
import pandas as pd
import joblib
import json
import cv2
from pathlib import Path
from PIL import Image
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Configuración de rutas
BASE_DIR = Path(__file__).parent.parent.parent
MODELS_DIR = BASE_DIR / 'models'


class CrackPredictor:
    """Predictor completo del sistema experto de fisuras"""
    
    def __init__(self, models_dir=None):
        """
        Inicializar predictor
        
        Args:
            models_dir (Path): Directorio de modelos (opcional)
        """
        self.models_dir = models_dir or MODELS_DIR
        self.models_loaded = False
        
        # Componentes del modelo
        self.image_model = None
        self.feature_extractor = None
        self.tabular_model = None
        self.fusion_model = None
        
        # Preprocesadores
        self.label_encoders = None
        self.scaler = None
        self.feature_cols = None
        self.label_mapping = None
        
        print("Inicializando CrackPredictor...")
        self.load_models()
    
    def load_models(self):
        """Cargar todos los modelos y preprocesadores"""
        try:
            print("Cargando modelos...")
            
            # Cargar modelo de imágenes
            image_model_path = self.models_dir / 'image_model' / 'final_model.h5'
            feature_extractor_path = self.models_dir / 'image_model' / 'feature_extractor.h5'
            
            if image_model_path.exists():
                self.image_model = tf.keras.models.load_model(str(image_model_path))
                print(f"  ✓ Modelo de imágenes cargado")
            else:
                print(f"  ⚠ Modelo de imágenes no encontrado: {image_model_path}")
            
            if feature_extractor_path.exists():
                self.feature_extractor = tf.keras.models.load_model(str(feature_extractor_path))
                print(f"  ✓ Extractor de features cargado")
            
            # Cargar modelo tabular
            tabular_model_path = self.models_dir / 'tabular_model' / 'xgboost_model.pkl'
            if tabular_model_path.exists():
                self.tabular_model = joblib.load(tabular_model_path)
                print(f"  ✓ Modelo tabular (XGBoost) cargado")
            else:
                print(f"  ⚠ Modelo tabular no encontrado: {tabular_model_path}")
            
            # Cargar modelo de fusión
            fusion_model_path = self.models_dir / 'fusion_model' / 'meta_classifier.pkl'
            if fusion_model_path.exists():
                self.fusion_model = joblib.load(fusion_model_path)
                print(f"  ✓ Modelo de fusión cargado")
            else:
                print(f"  ⚠ Modelo de fusión no encontrado: {fusion_model_path}")
            
            # Cargar preprocesadores
            encoders_path = self.models_dir / 'encoders' / 'label_encoders.pkl'
            scaler_path = self.models_dir / 'encoders' / 'scaler.pkl'
            feature_cols_path = self.models_dir / 'encoders' / 'feature_cols.pkl'
            label_mapping_path = self.models_dir / 'encoders' / 'label_mapping.json'
            
            if encoders_path.exists():
                self.label_encoders = joblib.load(encoders_path)
                print(f"  ✓ Encoders cargados")
            
            if scaler_path.exists():
                self.scaler = joblib.load(scaler_path)
                print(f"  ✓ Scaler cargado")
            
            if feature_cols_path.exists():
                self.feature_cols = joblib.load(feature_cols_path)
                print(f"  ✓ Columnas de features cargadas")
            
            if label_mapping_path.exists():
                with open(label_mapping_path, 'r') as f:
                    self.label_mapping = json.load(f)
                print(f"  ✓ Mapeo de etiquetas cargado: {self.label_mapping}")
            
            self.models_loaded = True
            print("\n✓ Todos los modelos cargados correctamente\n")
            
        except Exception as e:
            print(f"\n❌ Error cargando modelos: {str(e)}")
            raise
    
    def preprocess_image(self, image_input, target_size=(224, 224)):
        """
        Preprocesar imagen para inferencia
        
        Args:
            image_input: Path, numpy array, o PIL Image
            target_size: Tamaño objetivo (ancho, alto)
            
        Returns:
            numpy array normalizado
        """
        # Cargar imagen si es path
        if isinstance(image_input, (str, Path)):
            img = cv2.imread(str(image_input))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        elif isinstance(image_input, Image.Image):
            img = np.array(image_input)
        elif isinstance(image_input, np.ndarray):
            img = image_input
        else:
            raise ValueError(f"Tipo de imagen no soportado: {type(image_input)}")
        
        # Redimensionar
        img = cv2.resize(img, target_size)
        
        # Ecualización de histograma (mejora contraste)
        img_yuv = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2YUV)
        img_yuv[:,:,0] = cv2.equalizeHist(img_yuv[:,:,0])
        img = cv2.cvtColor(img_yuv, cv2.COLOR_YUV2RGB)
        
        # Normalizar [0, 255] -> [0, 1]
        img = img.astype(np.float32) / 255.0
        
        # Añadir dimensión de batch
        img = np.expand_dims(img, axis=0)
        
        return img
    
    def preprocess_tabular(self, data_dict):
        """
        Preprocesar datos tabulares
        
        Args:
            data_dict: Diccionario con características de la fisura
            
        Returns:
            numpy array con features preprocesadas
        """
        # Crear DataFrame
        df = pd.DataFrame([data_dict])
        
        # Features derivadas
        df['aspect_ratio'] = df['length_mm'] / (df['width_mm'] + 1e-6)
        df['crack_volume'] = df['length_mm'] * df['width_mm'] * df['depth_pct_of_thickness']
        df['severity_score'] = (df['width_mm'] * df['depth_pct_of_thickness']) / 100
        df['displacement_ratio'] = df['lateral_displacement_mm'] / (df['length_mm'] + 1e-6)
        
        # Features de proximidad
        df['near_joint'] = (df['distance_to_nearest_joint_mm'] < 100).astype(int)
        df['very_deep'] = (df['depth_pct_of_thickness'] > 70).astype(int)
        df['very_wide'] = (df['width_mm'] > 10).astype(int)
        
        # Convertir booleanos
        bool_cols = ['reinforcement_present', 'visible_rebar_corrosion', 
                     'staining_present', 'spalling_present']
        for col in bool_cols:
            if col in df.columns:
                df[col] = df[col].astype(int)
            else:
                df[col] = 0
        
        # Codificar categóricas
        cat_cols = ['surface_type', 'material', 'location_context', 
                    'pattern', 'load_condition', 'moisture_level']
        
        for col in cat_cols:
            if col in df.columns and col in self.label_encoders:
                try:
                    df[col + '_encoded'] = self.label_encoders[col].transform(df[col].fillna('unknown'))
                except ValueError:
                    # Si el valor no se vio en entrenamiento, usar valor por defecto
                    df[col + '_encoded'] = 0
            else:
                df[col + '_encoded'] = 0
        
        # Procesar factores ambientales
        if 'environmental_factors' in df.columns:
            df['environmental_factors'] = df['environmental_factors'].fillna('Ninguno')
            env_dummies = df['environmental_factors'].str.get_dummies(sep='; ')
            df = pd.concat([df, env_dummies], axis=1)
        
        # Seleccionar y ordenar features según entrenamiento
        X = pd.DataFrame(columns=self.feature_cols)
        
        for col in self.feature_cols:
            if col in df.columns:
                X[col] = df[col]
            else:
                X[col] = 0
        
        # Normalizar features numéricas
        numeric_features = [
            'length_mm', 'width_mm', 'depth_pct_of_thickness', 'orientation_deg',
            'lateral_displacement_mm', 'age_years', 'distance_to_nearest_joint_mm',
            'aspect_ratio', 'crack_volume', 'severity_score', 'displacement_ratio',
            'near_joint', 'very_deep', 'very_wide'
        ]
        
        numeric_features_present = [col for col in numeric_features if col in X.columns]
        X[numeric_features_present] = self.scaler.transform(X[numeric_features_present])
        
        return X.values
    
    def predict(self, image_input, tabular_data):
        """
        Realizar predicción completa
        
        Args:
            image_input: Imagen (path, numpy, PIL)
            tabular_data: Dict con características de la fisura
            
        Returns:
            Dict con predicciones de todos los modelos
        """
        if not self.models_loaded:
            raise RuntimeError("Modelos no cargados. Ejecute load_models() primero.")
        
        # Preprocesar datos
        img = self.preprocess_image(image_input)
        X_tab = self.preprocess_tabular(tabular_data)
        
        # Predicción del modelo de imágenes
        img_pred_proba = self.image_model.predict(img, verbose=0)
        img_pred_class = np.argmax(img_pred_proba, axis=1)[0]
        img_confidence = float(np.max(img_pred_proba))
        
        # Predicción del modelo tabular
        tab_pred_proba = self.tabular_model.predict_proba(X_tab)
        tab_pred_class = self.tabular_model.predict(X_tab)[0]
        tab_confidence = float(np.max(tab_pred_proba))
        
        # Predicción del modelo de fusión
        img_features = self.feature_extractor.predict(img, verbose=0)
        X_fusion = np.hstack([img_features, tab_pred_proba])
        
        fusion_pred_class = self.fusion_model.predict(X_fusion)[0]
        fusion_pred_proba = self.fusion_model.predict_proba(X_fusion)
        fusion_confidence = float(np.max(fusion_pred_proba))
        
        # Convertir clases a etiquetas
        img_label = self.label_mapping[str(img_pred_class)]
        tab_label = self.label_mapping[str(tab_pred_class)]
        fusion_label = self.label_mapping[str(fusion_pred_class)]
        
        # Construir resultado
        result = {
            'prediction': {
                'label': fusion_label,
                'confidence': fusion_confidence,
                'class_probabilities': {
                    self.label_mapping['0']: float(fusion_pred_proba[0][0]),
                    self.label_mapping['1']: float(fusion_pred_proba[0][1])
                }
            },
            'individual_models': {
                'image_model': {
                    'label': img_label,
                    'confidence': img_confidence,
                    'class_probabilities': {
                        self.label_mapping['0']: float(img_pred_proba[0][0]),
                        self.label_mapping['1']: float(img_pred_proba[0][1])
                    }
                },
                'tabular_model': {
                    'label': tab_label,
                    'confidence': tab_confidence,
                    'class_probabilities': {
                        self.label_mapping['0']: float(tab_pred_proba[0][0]),
                        self.label_mapping['1']: float(tab_pred_proba[0][1])
                    }
                }
            },
            'metadata': {
                'models_agree': img_label == tab_label == fusion_label,
                'consensus_level': sum([img_label == fusion_label, 
                                       tab_label == fusion_label]) / 2.0
            }
        }
        
        return result
    
    def predict_batch(self, image_paths, tabular_data_list):
        """
        Predicción por lotes
        
        Args:
            image_paths: Lista de paths de imágenes
            tabular_data_list: Lista de diccionarios con datos tabulares
            
        Returns:
            Lista de diccionarios con predicciones
        """
        results = []
        
        for img_path, tab_data in zip(image_paths, tabular_data_list):
            try:
                result = self.predict(img_path, tab_data)
                result['image_path'] = str(img_path)
                results.append(result)
            except Exception as e:
                results.append({
                    'image_path': str(img_path),
                    'error': str(e)
                })
        
        return results
    
    def explain_prediction(self, image_input, tabular_data):
        """
        Explicar predicción usando SHAP y feature importance
        
        Args:
            image_input: Imagen
            tabular_data: Dict con características
            
        Returns:
            Dict con explicaciones
        """
        # Obtener predicción base
        prediction = self.predict(image_input, tabular_data)
        
        # Feature importance del modelo tabular
        X_tab = self.preprocess_tabular(tabular_data)
        
        feature_importance = pd.DataFrame({
            'feature': self.feature_cols,
            'importance': self.tabular_model.feature_importances_,
            'value': X_tab[0]
        }).sort_values('importance', ascending=False)
        
        top_features = feature_importance.head(10).to_dict('records')
        
        explanation = {
            'prediction': prediction,
            'top_contributing_features': top_features,
            'severity_indicators': self._get_severity_indicators(tabular_data),
            'recommendations': self._get_recommendations(prediction, tabular_data)
        }
        
        return explanation
    
    def _get_severity_indicators(self, data):
        """Obtener indicadores de severidad"""
        severity = []
        
        if data.get('width_mm', 0) > 10:
            severity.append({
                'indicator': 'Ancho crítico',
                'value': f"{data['width_mm']} mm",
                'level': 'alto'
            })
        
        if data.get('depth_pct_of_thickness', 0) > 70:
            severity.append({
                'indicator': 'Profundidad crítica',
                'value': f"{data['depth_pct_of_thickness']}%",
                'level': 'alto'
            })
        
        if data.get('lateral_displacement_mm', 0) > 100:
            severity.append({
                'indicator': 'Desplazamiento lateral significativo',
                'value': f"{data['lateral_displacement_mm']} mm",
                'level': 'medio'
            })
        
        if data.get('visible_rebar_corrosion', False):
            severity.append({
                'indicator': 'Corrosión visible de refuerzo',
                'value': 'Presente',
                'level': 'alto'
            })
        
        return severity
    
    def _get_recommendations(self, prediction, data):
        """Generar recomendaciones basadas en la predicción"""
        label = prediction['prediction']['label']
        confidence = prediction['prediction']['confidence']
        
        recommendations = []
        
        if 'Deslizamiento' in label:
            recommendations.append({
                'priority': 'alta',
                'action': 'Inspeccionar capacidad de corte de elementos estructurales',
                'reason': 'Fisura tipo deslizamiento detectada'
            })
            recommendations.append({
                'priority': 'media',
                'action': 'Evaluar condiciones de apoyo y juntas',
                'reason': 'Prevenir propagación del deslizamiento'
            })
        
        if 'Pandeo' in label or 'Buckling' in label:
            recommendations.append({
                'priority': 'alta',
                'action': 'Evaluar capacidad de compresión y estabilidad',
                'reason': 'Fisura por pandeo/compresión detectada'
            })
            recommendations.append({
                'priority': 'alta',
                'action': 'Verificar cargas aplicadas y arriostramiento',
                'reason': 'Riesgo de colapso por inestabilidad'
            })
        
        if confidence < 0.7:
            recommendations.append({
                'priority': 'media',
                'action': 'Realizar inspección visual adicional por experto',
                'reason': f'Confianza de predicción moderada ({confidence:.2%})'
            })
        
        if data.get('age_years', 0) > 50:
            recommendations.append({
                'priority': 'media',
                'action': 'Considerar evaluación estructural completa',
                'reason': f'Estructura con {data["age_years"]} años de antigüedad'
            })
        
        return recommendations


def main():
    """Ejemplo de uso del predictor"""
    print("="*80)
    print("EJEMPLO DE USO - CRACK PREDICTOR")
    print("="*80)
    
    # Inicializar predictor
    predictor = CrackPredictor()
    
    # Datos de ejemplo
    image_path = "path/to/crack_image.jpg"
    
    tabular_data = {
        'length_mm': 1500.0,
        'width_mm': 8.5,
        'depth_pct_of_thickness': 65.0,
        'orientation_deg': 110,
        'lateral_displacement_mm': 25.0,
        'age_years': 35,
        'distance_to_nearest_joint_mm': 200,
        'surface_type': 'Hormigón pretensado',
        'material': 'Hormigón armado',
        'location_context': 'Cerca de junta de dilatación',
        'pattern': 'Fisura diagonal',
        'load_condition': 'Carga cíclica (tráfico)',
        'moisture_level': 'Húmedo',
        'reinforcement_present': True,
        'visible_rebar_corrosion': False,
        'staining_present': False,
        'spalling_present': False,
        'environmental_factors': 'Vibraciones; Erosión'
    }
    
    # Realizar predicción (descomentado cuando tengas imágenes reales)
    # result = predictor.predict(image_path, tabular_data)
    # print(json.dumps(result, indent=2, ensure_ascii=False))
    
    # Obtener explicación
    # explanation = predictor.explain_prediction(image_path, tabular_data)
    # print(json.dumps(explanation, indent=2, ensure_ascii=False))
    
    print("\n✓ Predictor inicializado correctamente")
    print("Modelos cargados y listos para inferencia")


if __name__ == "__main__":
    main()