"""
Training Script for Plant Disease Detection Model
"""

import os
import argparse
import numpy as np
from data_loader import PlantDiseaseDataLoader
from model import DiseaseDetectionModel
import json


def main():
    parser = argparse.ArgumentParser(description='Train Plant Disease Detection Model')
    parser.add_argument('--data_dir', type=str, default='plantvillage dataset/color',
                       help='Path to dataset directory')
    parser.add_argument('--img_size', type=int, nargs=2, default=[224, 224],
                       help='Image size (height width)')
    parser.add_argument('--model_type', type=str, default='efficientnet',
                       choices=['efficientnet', 'mobilenet', 'resnet', 'custom'],
                       help='Type of model to use')
    parser.add_argument('--epochs', type=int, default=30,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--max_samples', type=int, default=None,
                       help='Maximum samples per class (None for all)')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--fine_tune', action='store_true',
                       help='Fine-tune the model after initial training')
    
    args = parser.parse_args()
    
    # Create models directory
    os.makedirs('models', exist_ok=True)
    
    print("=" * 60)
    print("Plant Disease Detection Model Training")
    print("=" * 60)
    
    # Load data
    print("\n[1/5] Loading data...")
    data_loader = PlantDiseaseDataLoader(
        data_dir=args.data_dir,
        img_size=tuple(args.img_size)
    )
    
    X_train, X_test, y_train, y_test = data_loader.load_data(
        max_samples_per_class=args.max_samples
    )
    
    # Get class names
    class_names = data_loader.get_class_names()
    num_classes = len(class_names)
    
    print(f"\nClasses: {num_classes}")
    print(f"Sample classes: {class_names[:10]}")
    
    # Save class names
    with open('models/class_names.json', 'w') as f:
        json.dump(class_names.tolist(), f)
    
    # Create data generators
    print("\n[2/5] Creating data generators...")
    train_gen, val_gen = data_loader.get_data_generators(
        batch_size=args.batch_size,
        augmentation=True
    )
    
    # Build model
    print("\n[3/5] Building model...")
    model = DiseaseDetectionModel(
        num_classes=num_classes,
        img_size=tuple(args.img_size),
        model_type=args.model_type
    )
    model.build_model()
    model.compile_model(learning_rate=args.learning_rate)
    
    print(f"\nModel Summary:")
    model.model.summary()
    
    # Train model
    print("\n[4/5] Training model...")
    history = model.train(
        train_gen,
        val_gen,
        epochs=args.epochs
    )
    
    # Fine-tune if requested
    if args.fine_tune and args.model_type != 'custom':
        print("\n[5/5] Fine-tuning model...")
        model.fine_tune(train_gen, val_gen, epochs=10)
    
    # Save final model
    print("\nSaving model...")
    model.save_model('models/final_model.h5')
    
    # Evaluate model
    print("\nEvaluating model...")
    test_loss, test_accuracy = model.model.evaluate(
        X_test, y_test,
        verbose=1
    )
    
    print(f"\n{'='*60}")
    print("Training Complete!")
    print(f"{'='*60}")
    print(f"Test Accuracy: {test_accuracy*100:.2f}%")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"\nModel saved to: models/final_model.h5")
    print(f"Class names saved to: models/class_names.json")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()

