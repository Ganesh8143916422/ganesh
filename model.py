"""
CNN Model for Plant Disease Detection
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0, MobileNetV2, ResNet50
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau


class DiseaseDetectionModel:
    """CNN Model for plant disease detection"""
    
    def __init__(self, num_classes, img_size=(224, 224), model_type='efficientnet'):
        """
        Initialize model
        
        Args:
            num_classes: Number of disease classes
            img_size: Input image size
            model_type: Type of base model ('efficientnet', 'mobilenet', 'resnet', 'custom')
        """
        self.num_classes = num_classes
        self.img_size = img_size
        self.model_type = model_type
        self.model = None
        
    def build_model(self):
        """Build the CNN model"""
        if self.model_type == 'efficientnet':
            base_model = EfficientNetB0(
                weights='imagenet',
                include_top=False,
                input_shape=(*self.img_size, 3)
            )
        elif self.model_type == 'mobilenet':
            base_model = MobileNetV2(
                weights='imagenet',
                include_top=False,
                input_shape=(*self.img_size, 3)
            )
        elif self.model_type == 'resnet':
            base_model = ResNet50(
                weights='imagenet',
                include_top=False,
                input_shape=(*self.img_size, 3)
            )
        else:
            return self._build_custom_model()
        
        # Freeze base model initially
        base_model.trainable = False
        
        # Add custom layers
        inputs = keras.Input(shape=(*self.img_size, 3))
        x = base_model(inputs, training=False)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.3)(x)
        x = layers.Dense(512, activation='relu')(x)
        x = layers.Dropout(0.3)(x)
        x = layers.Dense(256, activation='relu')(x)
        outputs = layers.Dense(self.num_classes, activation='softmax')(x)
        
        self.model = keras.Model(inputs, outputs)
        
        return self.model
    
    def _build_custom_model(self):
        """Build a custom CNN model"""
        model = models.Sequential([
            layers.Conv2D(32, (3, 3), activation='relu', input_shape=(*self.img_size, 3)),
            layers.MaxPooling2D(2, 2),
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.MaxPooling2D(2, 2),
            layers.Conv2D(128, (3, 3), activation='relu'),
            layers.MaxPooling2D(2, 2),
            layers.Conv2D(256, (3, 3), activation='relu'),
            layers.MaxPooling2D(2, 2),
            layers.Flatten(),
            layers.Dropout(0.5),
            layers.Dense(512, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu'),
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        self.model = model
        return self.model
    
    def compile_model(self, learning_rate=0.001):
        """Compile the model"""
        self.model.compile(
            optimizer=Adam(learning_rate=learning_rate),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
    
    def get_callbacks(self, checkpoint_path='models/best_model.h5'):
        """Get training callbacks"""
        callbacks = [
            ModelCheckpoint(
                checkpoint_path,
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            ),
            EarlyStopping(
                monitor='val_accuracy',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            )
        ]
        return callbacks
    
    def train(self, train_generator, val_generator, epochs=50, steps_per_epoch=None):
        """Train the model"""
        if steps_per_epoch is None:
            steps_per_epoch = len(train_generator)
        
        history = self.model.fit(
            train_generator,
            epochs=epochs,
            steps_per_epoch=steps_per_epoch,
            validation_data=val_generator,
            validation_steps=len(val_generator),
            callbacks=self.get_callbacks(),
            verbose=1
        )
        
        return history
    
    def fine_tune(self, train_generator, val_generator, epochs=20):
        """Fine-tune the model by unfreezing base layers"""
        if self.model_type == 'custom':
            print("Fine-tuning not applicable for custom model")
            return None
        
        # Unfreeze base model
        self.model.layers[1].trainable = True
        
        # Recompile with lower learning rate
        self.model.compile(
            optimizer=Adam(learning_rate=1e-5),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        history = self.model.fit(
            train_generator,
            epochs=epochs,
            steps_per_epoch=len(train_generator),
            validation_data=val_generator,
            validation_steps=len(val_generator),
            callbacks=self.get_callbacks('models/finetuned_model.h5'),
            verbose=1
        )
        
        return history
    
    def predict(self, image):
        """Predict disease from image"""
        if len(image.shape) == 3:
            image = np.expand_dims(image, axis=0)
        predictions = self.model.predict(image)
        return predictions
    
    def save_model(self, filepath):
        """Save the model"""
        self.model.save(filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load a saved model"""
        self.model = keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")

