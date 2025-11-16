# src/models/image_model.py
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras import layers, Model

class ImageFeatureExtractor:
    def __init__(self, input_shape=(224, 224, 3)):
        self.input_shape = input_shape
        self.model = self._build_model()
    
    def _build_model(self):
        """Construir extractor de características"""
        # Modelo base preentrenado
        base_model = EfficientNetB0(
            weights='imagenet',
            include_top=False,
            input_shape=self.input_shape
        )
        
        # Congelar capas base
        base_model.trainable = False
        
        # Añadir capas de pooling
        inputs = layers.Input(shape=self.input_shape)
        x = base_model(inputs, training=False)
        x = layers.GlobalAveragePooling2D()(x)
        
        # Feature extractor
        feature_extractor = Model(inputs, x, name='feature_extractor')
        
        return feature_extractor
    
    def extract_features(self, images):
        """Extraer features de imágenes"""
        return self.model.predict(images, verbose=0)
    
    def fine_tune(self, X_train, y_train, epochs=10):
        """Fine-tuning opcional de últimas capas"""
        # Descongelar últimas 20 capas
        base_model = self.model.layers[1]
        base_model.trainable = True
        
        for layer in base_model.layers[:-20]:
            layer.trainable = False
        
        # Añadir clasificador
        x = self.model.output
        x = layers.Dense(128, activation='relu')(x)
        x = layers.Dropout(0.3)(x)
        outputs = layers.Dense(2, activation='softmax')(x)
        
        classifier = Model(self.model.input, outputs)
        
        classifier.compile(
            optimizer=tf.keras.optimizers.Adam(1e-5),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        history = classifier.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=16,
            validation_split=0.2,
            callbacks=[
                tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)
            ]
        )
        
        return classifier, history