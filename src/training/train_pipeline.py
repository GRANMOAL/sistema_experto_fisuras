"""
Pipeline completo de entrenamiento para el Sistema Experto de Predicción de Fisuras
Autor: Sistema Experto de IA
Fecha: 2024

Este script entrena el modelo híbrido (CNN + XGBoost + Fusión) para clasificar fisuras.
"""

import os
import sys
import numpy as np
import pandas as pd
import joblib
import json
from datetime import datetime
from pathlib import Path
import cv2
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras import layers, Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
import warnings
warnings.filterwarnings('ignore')

# Configuración de rutas
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / 'data'
MODELS_DIR = BASE_DIR / 'models'
RESULTS_DIR = BASE_DIR / 'results'

# Crear directorios si no existen
for dir_path in [MODELS_DIR, RESULTS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)
    (dir_path / 'image_model').mkdir(exist_ok=True)
    (dir_path / 'tabular_model').mkdir(exist_ok=True)
    (dir_path / 'fusion_model').mkdir(exist_ok=True)
    (dir_path / 'encoders').mkdir(exist_ok=True)


class CrackExpertTrainer:
    """Clase principal para entrenar el sistema experto de fisuras"""
    
    def __init__(self, config=None):
        """
        Inicializar el trainer
        
        Args:
            config (dict): Configuración personalizada
        """
        self.config = config or self._default_config()
        self.history = {
            'image_model': None,
            'tabular_model': None,
            'fusion_model': None,
            'metrics': {}
        }
        
        # Componentes del modelo
        self.image_preprocessor = None
        self.tabular_preprocessor = None
        self.image_model = None
        self.tabular_model = None
        self.fusion_model = None
        self.label_encoder = LabelEncoder()
        
        print("="*80)
        print("SISTEMA EXPERTO DE PREDICCIÓN DE FISURAS")
        print("Inicializando pipeline de entrenamiento...")
        print("="*80)
    
    def _default_config(self):
        """Configuración por defecto"""
        return {
            'csv_path': DATA_DIR / 'raw' / 'data/raw/fisuras_deslizamiento_pandeo.csv',
            'images_dir': DATA_DIR / 'raw' / 'images',
            'image_size': (224, 224),
            'batch_size': 16,
            'augmentation_factor': 10,
            'test_size': 0.2,
            'random_state': 42,
            'xgb_params': {
                'max_depth': [3, 5, 7],
                'learning_rate': [0.01, 0.1],
                'n_estimators': [100, 200],
                'min_child_weight': [1, 3],
                'subsample': [0.8, 1.0],
                'colsample_bytree': [0.8, 1.0]
            },
            'image_fine_tune_epochs': 15,
            'cv_folds': 5
        }
    
    def load_data(self):
        """Cargar y preparar los datos"""
        print("\n[1/6] Cargando datos...")
        
        # Cargar CSV
        df = pd.read_csv("data/raw/fisuras_deslizamiento_pandeo.csv")
        print(f"   ✓ CSV cargado: {len(df)} ejemplos")
        
        # Verificar balance de clases
        class_dist = df['recommended_label'].value_counts()
        print(f"\n   Distribución de clases:")
        for label, count in class_dist.items():
            print(f"   - {label}: {count} ({count/len(df)*100:.1f}%)")
        
        # Codificar etiquetas
        df['label_encoded'] = self.label_encoder.fit_transform(df['recommended_label'])
        
        # Guardar mapeo de etiquetas
        label_mapping = dict(enumerate(self.label_encoder.classes_))
        with open(MODELS_DIR / 'encoders' / 'label_mapping.json', 'w') as f:
            json.dump(label_mapping, f, indent=2)
        print(f"\n   ✓ Etiquetas codificadas: {label_mapping}")
        
        return df
    
    def prepare_tabular_features(self, df):
        """Preparar características tabulares"""
        print("\n[2/6] Preparando características tabulares...")
        
        # Crear features derivadas
        print("   → Creando features derivadas...")
        df['aspect_ratio'] = df['length_mm'] / (df['width_mm'] + 1e-6)
        df['crack_volume'] = df['length_mm'] * df['width_mm'] * df['depth_pct_of_thickness']
        df['severity_score'] = (df['width_mm'] * df['depth_pct_of_thickness']) / 100
        df['displacement_ratio'] = df['lateral_displacement_mm'] / (df['length_mm'] + 1e-6)
        
        # Features de proximidad
        df['near_joint'] = (df['distance_to_nearest_joint_mm'] < 100).astype(int)
        df['very_deep'] = (df['depth_pct_of_thickness'] > 70).astype(int)
        df['very_wide'] = (df['width_mm'] > 10).astype(int)
        
        # Convertir booleanos a numéricos
        bool_cols = ['reinforcement_present', 'visible_rebar_corrosion', 
                     'staining_present', 'spalling_present']
        for col in bool_cols:
            df[col] = df[col].astype(int)
        
        # Codificar categóricas
        print("   → Codificando variables categóricas...")
        cat_cols = ['surface_type', 'material', 'location_context', 
                    'pattern', 'load_condition', 'moisture_level']
        
        label_encoders = {}
        for col in cat_cols:
            le = LabelEncoder()
            df[col + '_encoded'] = le.fit_transform(df[col].fillna('unknown'))
            label_encoders[col] = le
        
        # Procesar factores ambientales (multi-label)
        print("   → Procesando factores ambientales...")
        df['environmental_factors'] = df['environmental_factors'].fillna('Ninguno')
        environmental_dummies = df['environmental_factors'].str.get_dummies(sep='; ')
        df = pd.concat([df, environmental_dummies], axis=1)
        
        # Seleccionar features finales para el modelo
        numeric_features = [
            'length_mm', 'width_mm', 'depth_pct_of_thickness', 'orientation_deg',
            'lateral_displacement_mm', 'age_years', 'distance_to_nearest_joint_mm',
            'aspect_ratio', 'crack_volume', 'severity_score', 'displacement_ratio',
            'near_joint', 'very_deep', 'very_wide'
        ]
        
        encoded_features = [col + '_encoded' for col in cat_cols]
        
        bool_features = bool_cols
        
        env_features = list(environmental_dummies.columns)
        
        feature_cols = numeric_features + encoded_features + bool_features + env_features
        
        X_tabular = df[feature_cols].copy()
        
        # Normalizar características numéricas
        print("   → Normalizando features numéricas...")
        scaler = StandardScaler()
        X_tabular[numeric_features] = scaler.fit_transform(X_tabular[numeric_features])
        
        # Guardar preprocesadores
        joblib.dump(label_encoders, MODELS_DIR / 'encoders' / 'label_encoders.pkl')
        joblib.dump(scaler, MODELS_DIR / 'encoders' / 'scaler.pkl')
        joblib.dump(feature_cols, MODELS_DIR / 'encoders' / 'feature_cols.pkl')
        
        print(f"   ✓ Features tabulares preparadas: {X_tabular.shape}")
        print(f"   ✓ Total de características: {len(feature_cols)}")
        
        return X_tabular, feature_cols
    
    def load_and_augment_images(self, df, augmentation=True):
        """Cargar y aumentar imágenes"""
        print("\n[3/6] Cargando y aumentando imágenes...")
        
        images_dir = self.config['images_dir']
        image_size = self.config['image_size']
        
        # Mapear IDs a rutas de imágenes
        # Asumiendo estructura: images/deslizamiento/id_X.jpg o images/pandeo/id_X.jpg
        image_paths = []
        labels = []
        valid_indices = []
        
        for idx, row in df.iterrows():
            img_id = row['id']
            label = row['recommended_label']
            
            # Buscar imagen en subcarpetas
            if 'Deslizamiento' in label:
                img_path = images_dir / 'deslizamiento' / f"{img_id}.jpg"
            else:
                img_path = images_dir / 'pandeo' / f"{img_id}.jpg"
            
            # Intentar con diferentes extensiones
            if not img_path.exists():
                for ext in ['.png', '.jpeg', '.JPG', '.PNG']:
                    img_path = img_path.with_suffix(ext)
                    if img_path.exists():
                        break
            
            if img_path.exists():
                image_paths.append(str(img_path))
                labels.append(row['label_encoded'])
                valid_indices.append(idx)
            else:
                print(f"   ⚠ Imagen no encontrada: {img_path}")
        
        print(f"   ✓ Imágenes encontradas: {len(image_paths)}/{len(df)}")
        
        # Cargar imágenes
        images = []
        for img_path in image_paths:
            img = cv2.imread(img_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, image_size)
            images.append(img)
        
        images = np.array(images, dtype=np.float32)
        labels = np.array(labels)
        
        print(f"   ✓ Imágenes cargadas: {images.shape}")
        
        # Data Augmentation
        if augmentation:
            print(f"   → Aplicando data augmentation (×{self.config['augmentation_factor']})...")
            
            datagen = ImageDataGenerator(
                rotation_range=30,
                width_shift_range=0.25,
                height_shift_range=0.25,
                shear_range=0.2,
                zoom_range=0.25,
                horizontal_flip=True,
                vertical_flip=True,
                brightness_range=[0.7, 1.3],
                fill_mode='reflect'
            )
            
            augmented_images = []
            augmented_labels = []
            
            for img, label in zip(images, labels):
                # Imagen original
                augmented_images.append(img)
                augmented_labels.append(label)
                
                # Generar aumentaciones
                img_reshaped = img.reshape((1,) + img.shape)
                aug_iter = datagen.flow(img_reshaped, batch_size=1)
                
                for _ in range(self.config['augmentation_factor'] - 1):
                    aug_img = next(aug_iter)[0]
                    augmented_images.append(aug_img)
                    augmented_labels.append(label)
            
            images = np.array(augmented_images, dtype=np.float32)
            labels = np.array(augmented_labels)
            
            print(f"   ✓ Dataset aumentado: {images.shape}")
        
        # Normalizar imágenes [0, 255] -> [0, 1]
        images = images / 255.0
        
        return images, labels, valid_indices
    
    def train_image_model(self, X_train_img, y_train_img, X_val_img, y_val_img):
        """Entrenar modelo de imágenes (CNN con Transfer Learning)"""
        print("\n[4/6] Entrenando modelo de imágenes (EfficientNetB0)...")
        
        # Construir modelo
        base_model = EfficientNetB0(
            weights='imagenet',
            include_top=False,
            input_shape=self.config['image_size'] + (3,)
        )
        
        # Congelar modelo base
        base_model.trainable = False
        
        # Construir modelo completo
        inputs = layers.Input(shape=self.config['image_size'] + (3,))
        x = base_model(inputs, training=False)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(256, activation='relu')(x)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(128, activation='relu')(x)
        x = layers.Dropout(0.3)(x)
        outputs = layers.Dense(2, activation='softmax')(x)
        
        model = Model(inputs, outputs, name='crack_classifier')
        
        # Compilar
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
        )
        
        print("   ✓ Arquitectura del modelo:")
        model.summary()
        
        # Callbacks
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=5,
                restore_best_weights=True,
                verbose=1
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=3,
                min_lr=1e-7,
                verbose=1
            ),
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(MODELS_DIR / 'image_model' / 'best_model.h5'),
                monitor='val_auc',
                mode='max',
                save_best_only=True,
                verbose=1
            )
        ]
        
        # Entrenar
        print("\n   → Entrenamiento inicial (modelo base congelado)...")
        history = model.fit(
            X_train_img, y_train_img,
            validation_data=(X_val_img, y_val_img),
            epochs=10,
            batch_size=self.config['batch_size'],
            callbacks=callbacks,
            verbose=1
        )
        
        # Fine-tuning
        print("\n   → Fine-tuning (descongelando últimas 30 capas)...")
        base_model.trainable = True
        
        for layer in base_model.layers[:-30]:
            layer.trainable = False
        
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
        )
        
        history_fine = model.fit(
            X_train_img, y_train_img,
            validation_data=(X_val_img, y_val_img),
            epochs=self.config['image_fine_tune_epochs'],
            batch_size=self.config['batch_size'],
            callbacks=callbacks,
            verbose=1
        )
        
        # Guardar modelo
        model.save(MODELS_DIR / 'image_model' / 'final_model.h5')
        print(f"\n   ✓ Modelo guardado en: {MODELS_DIR / 'image_model' / 'final_model.h5'}")
        
        # Construir extractor de features
        feature_extractor = Model(
            inputs=model.input,
            outputs=model.layers[-4].output,  # Capa antes de la clasificación
            name='feature_extractor'
        )
        feature_extractor.save(MODELS_DIR / 'image_model' / 'feature_extractor.h5')
        
        self.image_model = model
        self.history['image_model'] = {
            'initial': history.history,
            'fine_tune': history_fine.history
        }
        
        return model, feature_extractor
    
    def train_tabular_model(self, X_train_tab, y_train_tab):
        """Entrenar modelo tabular (XGBoost)"""
        print("\n[5/6] Entrenando modelo tabular (XGBoost)...")
        
        # Configuración base de XGBoost
        xgb_base = xgb.XGBClassifier(
            objective='binary:logistic',
            random_state=self.config['random_state'],
            eval_metric='logloss',
            use_label_encoder=False
        )
        
        # Búsqueda de hiperparámetros con validación cruzada
        print("   → Búsqueda de hiperparámetros (GridSearchCV)...")
        
        from sklearn.model_selection import GridSearchCV
        
        grid_search = GridSearchCV(
            xgb_base,
            param_grid=self.config['xgb_params'],
            cv=StratifiedKFold(n_splits=self.config['cv_folds'], shuffle=True, random_state=42),
            scoring='f1_weighted',
            n_jobs=-1,
            verbose=2
        )
        
        grid_search.fit(X_train_tab, y_train_tab)
        
        best_model = grid_search.best_estimator_
        
        print(f"\n   ✓ Mejores hiperparámetros encontrados:")
        for param, value in grid_search.best_params_.items():
            print(f"      - {param}: {value}")
        print(f"   ✓ Mejor score F1 (CV): {grid_search.best_score_:.4f}")
        
        # Guardar modelo
        joblib.dump(best_model, MODELS_DIR / 'tabular_model' / 'xgboost_model.pkl')
        
        # Guardar feature importance
        feature_importance = pd.DataFrame({
            'feature': joblib.load(MODELS_DIR / 'encoders' / 'feature_cols.pkl'),
            'importance': best_model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        feature_importance.to_csv(MODELS_DIR / 'tabular_model' / 'feature_importance.csv', index=False)
        
        print(f"\n   ✓ Top 10 características más importantes:")
        for idx, row in feature_importance.head(10).iterrows():
            print(f"      {row['feature']}: {row['importance']:.4f}")
        
        self.tabular_model = best_model
        self.history['tabular_model'] = {
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_,
            'cv_results': grid_search.cv_results_
        }
        
        return best_model
    
    def train_fusion_model(self, X_train_img, X_train_tab, y_train, X_val_img, X_val_tab, y_val):
        """Entrenar modelo de fusión"""
        print("\n[6/6] Entrenando modelo de fusión (Stacking)...")
        
        # Extraer features de imágenes
        print("   → Extrayendo features de imágenes...")
        feature_extractor = tf.keras.models.load_model(
            MODELS_DIR / 'image_model' / 'feature_extractor.h5'
        )
        
        img_features_train = feature_extractor.predict(X_train_img, verbose=0)
        img_features_val = feature_extractor.predict(X_val_img, verbose=0)
        
        # Obtener probabilidades del modelo tabular
        print("   → Obteniendo probabilidades del modelo tabular...")
        tab_probs_train = self.tabular_model.predict_proba(X_train_tab)
        tab_probs_val = self.tabular_model.predict_proba(X_val_tab)
        
        # Combinar features
        X_fusion_train = np.hstack([img_features_train, tab_probs_train])
        X_fusion_val = np.hstack([img_features_val, tab_probs_val])
        
        print(f"   ✓ Features de fusión: {X_fusion_train.shape}")
        
        # Entrenar meta-modelo
        print("   → Entrenando meta-clasificador (Logistic Regression)...")
        meta_model = LogisticRegression(
            max_iter=1000,
            random_state=self.config['random_state'],
            class_weight='balanced',
            solver='lbfgs'
        )
        
        meta_model.fit(X_fusion_train, y_train)
        
        # Evaluar
        train_score = meta_model.score(X_fusion_train, y_train)
        val_score = meta_model.score(X_fusion_val, y_val)
        
        print(f"\n   ✓ Accuracy en entrenamiento: {train_score:.4f}")
        print(f"   ✓ Accuracy en validación: {val_score:.4f}")
        
        # Guardar modelo
        joblib.dump(meta_model, MODELS_DIR / 'fusion_model' / 'meta_classifier.pkl')
        
        self.fusion_model = meta_model
        
        return meta_model
    
    def evaluate_models(self, X_test_img, X_test_tab, y_test):
        """Evaluar todos los modelos"""
        print("\n" + "="*80)
        print("EVALUACIÓN FINAL DE MODELOS")
        print("="*80)
        
        # Cargar modelos
        image_model = tf.keras.models.load_model(MODELS_DIR / 'image_model' / 'final_model.h5')
        feature_extractor = tf.keras.models.load_model(MODELS_DIR / 'image_model' / 'feature_extractor.h5')
        tabular_model = joblib.load(MODELS_DIR / 'tabular_model' / 'xgboost_model.pkl')
        fusion_model = joblib.load(MODELS_DIR / 'fusion_model' / 'meta_classifier.pkl')
        
        # Predicciones
        print("\n[1/3] Evaluando modelo de imágenes...")
        y_pred_img = np.argmax(image_model.predict(X_test_img, verbose=0), axis=1)
        y_proba_img = image_model.predict(X_test_img, verbose=0)
        
        print("\n[2/3] Evaluando modelo tabular...")
        y_pred_tab = tabular_model.predict(X_test_tab)
        y_proba_tab = tabular_model.predict_proba(X_test_tab)
        
        print("\n[3/3] Evaluando modelo de fusión...")
        img_features_test = feature_extractor.predict(X_test_img, verbose=0)
        X_fusion_test = np.hstack([img_features_test, y_proba_tab])
        y_pred_fusion = fusion_model.predict(X_fusion_test)
        y_proba_fusion = fusion_model.predict_proba(X_fusion_test)
        
        # Métricas
        models = {
            'Modelo de Imágenes (CNN)': (y_pred_img, y_proba_img),
            'Modelo Tabular (XGBoost)': (y_pred_tab, y_proba_tab),
            'Modelo de Fusión (Final)': (y_pred_fusion, y_proba_fusion)
        }
        
        results = {}
        
        for model_name, (y_pred, y_proba) in models.items():
            print(f"\n{'='*80}")
            print(f"{model_name}")
            print(f"{'='*80}")
            
            # Classification report
            report = classification_report(y_test, y_pred, target_names=self.label_encoder.classes_)
            print(report)
            
            # Métricas adicionales
            f1 = f1_score(y_test, y_pred, average='weighted')
            auc = roc_auc_score(y_test, y_proba[:, 1])
            
            print(f"\nF1-Score (weighted): {f1:.4f}")
            print(f"ROC-AUC Score: {auc:.4f}")
            
            # Matriz de confusión
            cm = confusion_matrix(y_test, y_pred)
            
            results[model_name] = {
                'predictions': y_pred,
                'probabilities': y_proba,
                'f1_score': f1,
                'roc_auc': auc,
                'confusion_matrix': cm,
                'classification_report': report
            }
        
        # Guardar resultados
        self.history['metrics'] = results
        
        # Visualizar matrices de confusión
        self._plot_confusion_matrices(results)
        
        # Guardar métricas
        metrics_summary = {
            model_name: {
                'f1_score': float(metrics['f1_score']),
                'roc_auc': float(metrics['roc_auc'])
            }
            for model_name, metrics in results.items()
        }
        
        with open(RESULTS_DIR / 'metrics_summary.json', 'w') as f:
            json.dump(metrics_summary, f, indent=2)
        
        print(f"\n✓ Resultados guardados en: {RESULTS_DIR}")
        
        return results
    
    def _plot_confusion_matrices(self, results):
        """Graficar matrices de confusión"""
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        for idx, (model_name, metrics) in enumerate(results.items()):
            cm = metrics['confusion_matrix']
            
            sns.heatmap(
                cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=self.label_encoder.classes_,
                yticklabels=self.label_encoder.classes_,
                ax=axes[idx]
            )
            
            axes[idx].set_title(f'{model_name}\nF1: {metrics["f1_score"]:.3f} | AUC: {metrics["roc_auc"]:.3f}')
            axes[idx].set_ylabel('Real')
            axes[idx].set_xlabel('Predicho')
        
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / 'confusion_matrices.png', dpi=150, bbox_inches='tight')
        print(f"\n✓ Matrices de confusión guardadas en: {RESULTS_DIR / 'confusion_matrices.png'}")
        plt.close()
    
    def run_full_pipeline(self):
        """Ejecutar pipeline completo de entrenamiento"""
        start_time = datetime.now()
        print(f"\nInicio: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        
        try:
            # 1. Cargar datos
            df = self.load_data()
            
            # 2. Preparar features tabulares
            X_tabular, feature_cols = self.prepare_tabular_features(df)
            y = df['label_encoded'].values
            
            # 3. Cargar imágenes
            X_images, y_images, valid_indices = self.load_and_augment_images(df, augmentation=True)
            
            # Alinear datos tabulares con imágenes válidas
            X_tabular_aligned = X_tabular.iloc[valid_indices].values
            y_aligned = y[valid_indices]
            
            # 4. Split train/test
            indices = np.arange(len(X_images))
            train_idx, test_idx = train_test_split(
                indices,
                test_size=self.config['test_size'],
                random_state=self.config['random_state'],
                stratify=y_images
            )
            
            X_train_img, X_test_img = X_images[train_idx], X_images[test_idx]
            X_train_tab, X_test_tab = X_tabular_aligned[train_idx], X_tabular_aligned[test_idx]
            y_train, y_test = y_images[train_idx], y_images[test_idx]
            
            # Split adicional para validación
            train_idx2, val_idx = train_test_split(
                np.arange(len(X_train_img)),
                test_size=0.2,
                random_state=self.config['random_state'],
                stratify=y_train
            )
            
            X_train_img_final, X_val_img = X_train_img[train_idx2], X_train_img[val_idx]
            X_train_tab_final, X_val_tab = X_train_tab[train_idx2], X_train_tab[val_idx]
            y_train_final, y_val = y_train[train_idx2], y_train[val_idx]
            
            print(f"\n✓ Datos divididos:")
            print(f"   - Entrenamiento: {len(X_train_img_final)} ejemplos")
            print(f"   - Validación: {len(X_val_img)} ejemplos")
            print(f"   - Test: {len(X_test_img)} ejemplos")
            
            # 5. Entrenar modelo de imágenes
            image_model, feature_extractor = self.train_image_model(
                X_train_img_final, y_train_final,
                X_val_img, y_val
            )
            
            # 6. Entrenar modelo tabular
            tabular_model = self.train_tabular_model(X_train_tab_final, y_train_final)
            
            # 7. Entrenar modelo de fusión
            fusion_model = self.train_fusion_model(
                X_train_img_final, X_train_tab_final, y_train_final,
                X_val_img, X_val_tab, y_val
            )
            
            # 8. Evaluación final
            results = self.evaluate_models(X_test_img, X_test_tab, y_test)
            
            # 9. Guardar historial completo
            self._save_training_history()
            
            end_time = datetime.now()
            duration = end_time - start_time
            
            print("\n" + "="*80)
            print("ENTRENAMIENTO COMPLETADO CON ÉXITO")
            print("="*80)
            print(f"Inicio: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"Fin: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"Duración: {duration}")
            print(f"\nModelos guardados en: {MODELS_DIR}")
            print(f"Resultados guardados en: {RESULTS_DIR}")
            
            # Resumen de métricas finales
            print("\n" + "="*80)
            print("RESUMEN DE RENDIMIENTO")
            print("="*80)
            for model_name, metrics in results.items():
                print(f"\n{model_name}:")
                print(f"  F1-Score: {metrics['f1_score']:.4f}")
                print(f"  ROC-AUC: {metrics['roc_auc']:.4f}")
            
            return results
            
        except Exception as e:
            print(f"\n❌ ERROR durante el entrenamiento: {str(e)}")
            import traceback
            traceback.print_exc()
            raise
    
    def _save_training_history(self):
        """Guardar historial de entrenamiento"""
        history_path = RESULTS_DIR / 'training_history.json'
        
        # Convertir numpy arrays a listas para serialización
        history_serializable = {}
        
        for key, value in self.history.items():
            if key == 'metrics':
                history_serializable[key] = {
                    model_name: {
                        'f1_score': float(m['f1_score']),
                        'roc_auc': float(m['roc_auc']),
                        'confusion_matrix': m['confusion_matrix'].tolist()
                    }
                    for model_name, m in value.items()
                }
            elif key in ['image_model', 'tabular_model', 'fusion_model']:
                if value:
                    history_serializable[key] = str(value)
            else:
                history_serializable[key] = value
        
        with open(history_path, 'w') as f:
            json.dump(history_serializable, f, indent=2)
        
        print(f"\n✓ Historial guardado en: {history_path}")
    
    def plot_training_curves(self):
        """Graficar curvas de entrenamiento"""
        if self.history['image_model'] is None:
            print("⚠ No hay historial de entrenamiento disponible")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Historia inicial
        initial_history = self.history['image_model']['initial']
        fine_tune_history = self.history['image_model']['fine_tune']
        
        # Loss
        axes[0, 0].plot(initial_history['loss'], label='Train (Initial)', color='blue')
        axes[0, 0].plot(initial_history['val_loss'], label='Val (Initial)', color='blue', linestyle='--')
        
        offset = len(initial_history['loss'])
        axes[0, 0].plot(range(offset, offset + len(fine_tune_history['loss'])), 
                        fine_tune_history['loss'], label='Train (Fine-tune)', color='red')
        axes[0, 0].plot(range(offset, offset + len(fine_tune_history['val_loss'])), 
                        fine_tune_history['val_loss'], label='Val (Fine-tune)', color='red', linestyle='--')
        
        axes[0, 0].set_xlabel('Época')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Pérdida durante el Entrenamiento')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Accuracy
        axes[0, 1].plot(initial_history['accuracy'], label='Train (Initial)', color='blue')
        axes[0, 1].plot(initial_history['val_accuracy'], label='Val (Initial)', color='blue', linestyle='--')
        axes[0, 1].plot(range(offset, offset + len(fine_tune_history['accuracy'])), 
                        fine_tune_history['accuracy'], label='Train (Fine-tune)', color='red')
        axes[0, 1].plot(range(offset, offset + len(fine_tune_history['val_accuracy'])), 
                        fine_tune_history['val_accuracy'], label='Val (Fine-tune)', color='red', linestyle='--')
        
        axes[0, 1].set_xlabel('Época')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].set_title('Precisión durante el Entrenamiento')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # AUC
        axes[1, 0].plot(initial_history['auc'], label='Train (Initial)', color='blue')
        axes[1, 0].plot(initial_history['val_auc'], label='Val (Initial)', color='blue', linestyle='--')
        axes[1, 0].plot(range(offset, offset + len(fine_tune_history['auc'])), 
                        fine_tune_history['auc'], label='Train (Fine-tune)', color='red')
        axes[1, 0].plot(range(offset, offset + len(fine_tune_history['val_auc'])), 
                        fine_tune_history['val_auc'], label='Val (Fine-tune)', color='red', linestyle='--')
        
        axes[1, 0].set_xlabel('Época')
        axes[1, 0].set_ylabel('AUC')
        axes[1, 0].set_title('AUC durante el Entrenamiento')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Comparación final de modelos
        if self.history['metrics']:
            model_names = list(self.history['metrics'].keys())
            f1_scores = [self.history['metrics'][m]['f1_score'] for m in model_names]
            auc_scores = [self.history['metrics'][m]['roc_auc'] for m in model_names]
            
            x = np.arange(len(model_names))
            width = 0.35
            
            axes[1, 1].bar(x - width/2, f1_scores, width, label='F1-Score', color='steelblue')
            axes[1, 1].bar(x + width/2, auc_scores, width, label='ROC-AUC', color='coral')
            
            axes[1, 1].set_ylabel('Score')
            axes[1, 1].set_title('Comparación de Modelos')
            axes[1, 1].set_xticks(x)
            axes[1, 1].set_xticklabels([m.split('(')[0].strip() for m in model_names], rotation=45, ha='right')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3, axis='y')
            axes[1, 1].set_ylim([0, 1])
        
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / 'training_curves.png', dpi=150, bbox_inches='tight')
        print(f"\n✓ Curvas de entrenamiento guardadas en: {RESULTS_DIR / 'training_curves.png'}")
        plt.close()


def main():
    """Función principal para ejecutar el entrenamiento"""
    print("""
    ╔════════════════════════════════════════════════════════════════════════╗
    ║                                                                        ║
    ║         SISTEMA EXPERTO DE PREDICCIÓN DE FISURAS                      ║
    ║         Pipeline de Entrenamiento v1.0                                ║
    ║                                                                        ║
    ║         Modelos: CNN + XGBoost + Fusión                               ║
    ║         Autor: Sistema Experto de IA                                  ║
    ║                                                                        ║
    ╚════════════════════════════════════════════════════════════════════════╝
    """)
    
    # Configuración personalizada (opcional)
    config = {
        'csv_path': DATA_DIR / 'raw' / 'fisuras_deslizamiento_pandeo.csv',
        'images_dir': DATA_DIR / 'raw' / 'images',
        'image_size': (224, 224),
        'batch_size': 16,
        'augmentation_factor': 10,
        'test_size': 0.2,
        'random_state': 42,
        'xgb_params': {
            'max_depth': [3, 5, 7],
            'learning_rate': [0.01, 0.1],
            'n_estimators': [100, 200],
            'min_child_weight': [1, 3],
            'subsample': [0.8, 1.0],
            'colsample_bytree': [0.8, 1.0]
        },
        'image_fine_tune_epochs': 15,
        'cv_folds': 5
    }
    
    # Crear trainer
    trainer = CrackExpertTrainer(config=config)
    
    # Ejecutar pipeline completo
    try:
        results = trainer.run_full_pipeline()
        
        # Generar gráficos
        print("\nGenerando visualizaciones...")
        trainer.plot_training_curves()
        
        print("\n" + "="*80)
        print("PROCESO COMPLETADO EXITOSAMENTE")
        print("="*80)
        print("\nPróximos pasos:")
        print("1. Revisar métricas en:", RESULTS_DIR)
        print("2. Revisar modelos en:", MODELS_DIR)
        print("3. Ejecutar inferencia con: python src/inference/predictor.py")
        print("4. Iniciar API Flask con: python app.py")
        
        return results
        
    except Exception as e:
        print("\n" + "="*80)
        print("ERROR EN EL ENTRENAMIENTO")
        print("="*80)
        print(f"\n{str(e)}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    # Configurar GPU (opcional)
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"\n✓ GPU detectada y configurada: {len(gpus)} dispositivo(s)")
        except RuntimeError as e:
            print(f"\n⚠ Error al configurar GPU: {e}")
    else:
        print("\n⚠ No se detectó GPU, entrenando en CPU")
    
    # Ejecutar entrenamiento
    results = main()