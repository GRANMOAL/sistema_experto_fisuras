# src/preprocessing/image_preprocessing.py
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import cv2
import numpy as np

class ImagePreprocessor:
    def __init__(self, target_size=(224, 224)):
        self.target_size = target_size
        
        # Augmentation agresivo (×10 imágenes)
        self.augmentor = ImageDataGenerator(
            rotation_range=30,
            width_shift_range=0.25,
            height_shift_range=0.25,
            shear_range=0.2,
            zoom_range=0.25,
            horizontal_flip=True,
            vertical_flip=True,
            brightness_range=[0.7, 1.3],
            fill_mode='reflect',
            preprocessing_function=self.custom_preprocessing
        )
    
    def custom_preprocessing(self, img):
        """Preprocesamiento personalizado para fisuras"""
        # Ecualización de histograma
        img_yuv = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2YUV)
        img_yuv[:,:,0] = cv2.equalizeHist(img_yuv[:,:,0])
        img = cv2.cvtColor(img_yuv, cv2.COLOR_YUV2RGB)
        
        # Normalización
        img = img.astype(np.float32) / 255.0
        return img
    
    def load_and_preprocess(self, image_path):
        """Cargar y preprocesar imagen individual"""
        img = cv2.imread(image_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, self.target_size)
        img = self.custom_preprocessing(img)
        return img