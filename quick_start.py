"""
Quick Start Script - Trains a small model for quick testing
"""

import os
from data_loader import PlantDiseaseDataLoader
from model import DiseaseDetectionModel
import json

def quick_train():
    """Quick training with limited samples for testing"""
    print("=" * 60)
    print("Quick Start - Training Small Model")
    print("=" * 60)
    
    # Create models directory
    os.makedirs('models', exist_ok=True)
    
    # Load data with limited samples
    print("\nLoading data (limited samples for quick training)...")
    data_loader = PlantDiseaseDataLoader(
        data_dir='plantvillage dataset/color',
        img_size=(224, 224)
    )
    
    # Use only 50 samples per class for quick training (reduced to save memory)
    X_train, X_test, y_train, y_test = data_loader.load_data(
        max_samples_per_class=50
    )
    
    class_names = data_loader.get_class_names()
    num_classes = len(class_names)
    
    print(f"\nClasses: {num_classes}")
    
    # Save class names
    with open('models/class_names.json', 'w') as f:
        json.dump(class_names.tolist(), f)
    
    # Create data generators
    print("\nCreating data generators...")
    train_gen, val_gen = data_loader.get_data_generators(
        batch_size=16,
        augmentation=True
    )
    
    # Build model (use MobileNet for faster training)
    print("\nBuilding MobileNet model...")
    model = DiseaseDetectionModel(
        num_classes=num_classes,
        img_size=(224, 224),
        model_type='mobilenet'
    )
    model.build_model()
    model.compile_model(learning_rate=0.001)
    
    print("\nModel Summary:")
    model.model.summary()
    
    # Train for fewer epochs
    print("\nTraining model (5 epochs for quick start)...")
    history = model.train(
        train_gen,
        val_gen,
        epochs=5
    )
    
    # Save model
    print("\nSaving model...")
    model.save_model('models/final_model.h5')
    
    # Evaluate
    print("\nEvaluating model...")
    test_loss, test_accuracy = model.model.evaluate(
        X_test, y_test,
        verbose=1
    )
    
    print(f"\n{'='*60}")
    print("Quick Training Complete!")
    print(f"{'='*60}")
    print(f"Test Accuracy: {test_accuracy*100:.2f}%")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"\nNote: This is a quick training run. For better accuracy,")
    print(f"use train.py with more epochs and samples.")
    print(f"{'='*60}")

if __name__ == '__main__':
    quick_train()

