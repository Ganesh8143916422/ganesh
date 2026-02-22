"""
Data Loading and Preprocessing Module
Handles loading and preprocessing of PlantVillage dataset
"""

import os
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import pandas as pd


class PlantDiseaseDataLoader:
    """Class to load and preprocess PlantVillage dataset"""
    
    def __init__(self, data_dir='plantvillage dataset/color', img_size=(224, 224)):
        """
        Initialize data loader
        
        Args:
            data_dir: Path to the color images directory
            img_size: Target image size (height, width)
        """
        self.data_dir = data_dir
        self.img_size = img_size
        self.classes = []
        self.label_encoder = LabelEncoder()
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        
    def load_data(self, test_size=0.2, max_samples_per_class=None, random_state=42):
        """
        Load images and labels from directory structure
        
        Args:
            test_size: Proportion of data to use for testing
            max_samples_per_class: Maximum samples per class (None for all)
            random_state: Random seed
            
        Returns:
            X_train, X_test, y_train, y_test: Training and testing data
        """
        images = []
        labels = []
        
        # Get all class directories
        class_dirs = [d for d in os.listdir(self.data_dir) 
                     if os.path.isdir(os.path.join(self.data_dir, d))]
        class_dirs.sort()
        
        print(f"Found {len(class_dirs)} classes")
        
        for class_name in class_dirs:
            class_path = os.path.join(self.data_dir, class_name)
            image_files = [f for f in os.listdir(class_path) 
                          if f.lower().endswith(('.jpg', '.jpeg', '.png', '.JPG'))]
            
            if max_samples_per_class:
                image_files = image_files[:max_samples_per_class]
            
            print(f"Loading {len(image_files)} images from {class_name}...")
            
            for img_file in image_files:
                try:
                    img_path = os.path.join(class_path, img_file)
                    img = Image.open(img_path)
                    img = img.convert('RGB')
                    img = img.resize(self.img_size)
                    img_array = np.array(img, dtype=np.float32) / 255.0  # Normalize to [0, 1] and use float32
                    
                    images.append(img_array)
                    labels.append(class_name)
                except Exception as e:
                    print(f"Error loading {img_path}: {e}")
                    continue
        
        # Convert to numpy arrays (use float32 to save memory)
        X = np.array(images, dtype=np.float32)
        y = np.array(labels)
        
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        self.classes = self.label_encoder.classes_
        
        print(f"\nTotal images loaded: {len(X)}")
        print(f"Number of classes: {len(self.classes)}")
        print(f"Image shape: {X[0].shape}")
        
        # Split data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y_encoded, test_size=test_size, random_state=random_state, stratify=y_encoded
        )
        
        print(f"\nTraining samples: {len(self.X_train)}")
        print(f"Testing samples: {len(self.X_test)}")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def get_class_names(self):
        """Get list of class names"""
        return self.classes
    
    def get_data_generators(self, batch_size=32, augmentation=True):
        """
        Create data generators with optional augmentation
        
        Args:
            batch_size: Batch size for training
            augmentation: Whether to apply data augmentation
            
        Returns:
            train_generator, validation_generator
        """
        if augmentation:
            train_datagen = ImageDataGenerator(
                rotation_range=20,
                width_shift_range=0.2,
                height_shift_range=0.2,
                horizontal_flip=True,
                zoom_range=0.2,
                shear_range=0.2,
                fill_mode='nearest'
            )
        else:
            train_datagen = ImageDataGenerator()
        
        val_datagen = ImageDataGenerator()
        
        train_generator = train_datagen.flow(
            self.X_train, self.y_train,
            batch_size=batch_size,
            shuffle=True
        )
        
        val_generator = val_datagen.flow(
            self.X_test, self.y_test,
            batch_size=batch_size,
            shuffle=False
        )
        
        return train_generator, val_generator
    
    def get_class_distribution(self):
        """Get distribution of classes in the dataset"""
        unique, counts = np.unique(self.y_train, return_counts=True)
        distribution = {}
        for idx, count in zip(unique, counts):
            distribution[self.classes[idx]] = count
        return distribution

