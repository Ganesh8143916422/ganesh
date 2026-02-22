"""
Example usage script demonstrating how to use the modules
"""

import numpy as np
from PIL import Image
from model import DiseaseDetectionModel
from risk_assessment import DiseaseRiskAssessment
from data_loader import PlantDiseaseDataLoader

def example_disease_detection():
    """Example: Single image disease detection"""
    print("=" * 60)
    print("Example: Disease Detection")
    print("=" * 60)
    
    # Load model (assuming it's already trained)
    try:
        model = DiseaseDetectionModel(num_classes=38, img_size=(224, 224))
        model.load_model('models/final_model.h5')
        
        # Load class names
        import json
        with open('models/class_names.json', 'r') as f:
            class_names = json.load(f)
        
        # Example: Create a dummy image (in real usage, load from file)
        dummy_image = np.random.rand(224, 224, 3)
        
        # Predict
        predictions = model.predict(dummy_image)
        
        # Risk assessment
        risk_assessor = DiseaseRiskAssessment()
        risk_result = risk_assessor.calculate_risk_score(
            predictions[0],
            class_names
        )
        
        print(f"\nDetected Disease: {risk_result['disease']}")
        print(f"Risk Level: {risk_result['risk_level']}")
        print(f"Confidence: {risk_result['confidence']*100:.2f}%")
        print(f"Recommendation: {risk_result['recommendation']}")
        
    except FileNotFoundError:
        print("Model not found. Please train the model first using train.py")
    except Exception as e:
        print(f"Error: {e}")


def example_data_loading():
    """Example: Loading and preprocessing data"""
    print("\n" + "=" * 60)
    print("Example: Data Loading")
    print("=" * 60)
    
    data_loader = PlantDiseaseDataLoader(
        data_dir='plantvillage dataset/color',
        img_size=(224, 224)
    )
    
    # Load data (with limited samples for example)
    X_train, X_test, y_train, y_test = data_loader.load_data(
        max_samples_per_class=10  # Just 10 samples per class for example
    )
    
    print(f"\nTraining samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    print(f"Number of classes: {len(data_loader.get_class_names())}")
    print(f"Image shape: {X_train[0].shape}")
    
    # Get class distribution
    distribution = data_loader.get_class_distribution()
    print(f"\nClass distribution (first 5):")
    for i, (class_name, count) in enumerate(list(distribution.items())[:5]):
        print(f"  {class_name}: {count} samples")


def example_risk_assessment():
    """Example: Risk assessment"""
    print("\n" + "=" * 60)
    print("Example: Risk Assessment")
    print("=" * 60)
    
    risk_assessor = DiseaseRiskAssessment()
    
    # Example predictions (simulating model output)
    class_names = ['Apple___Apple_scab', 'Apple___healthy', 'Corn_(maize)___Common_rust_']
    
    # Simulate a prediction for Apple scab with high confidence
    predictions = np.array([0.85, 0.10, 0.05])  # High confidence for Apple scab
    
    risk_result = risk_assessor.calculate_risk_score(
        predictions,
        class_names
    )
    
    print(f"\nDisease: {risk_result['disease']}")
    print(f"Risk Level: {risk_result['risk_level']}")
    print(f"Risk Score: {risk_result['risk_score']:.2f}")
    print(f"Severity: {risk_result.get('severity', 'Unknown')}")
    print(f"Treatment: {risk_result.get('treatment', 'Unknown')}")
    print(f"Prevention: {risk_result.get('prevention', 'Unknown')}")
    
    # Field-level assessment
    print("\n" + "-" * 60)
    print("Field-Level Assessment Example")
    print("-" * 60)
    
    # Simulate multiple predictions from a field
    multiple_predictions = [
        np.array([0.8, 0.15, 0.05]),   # Apple scab
        np.array([0.7, 0.2, 0.1]),     # Apple scab
        np.array([0.1, 0.85, 0.05]),   # Healthy
        np.array([0.75, 0.2, 0.05]),   # Apple scab
        np.array([0.1, 0.8, 0.1]),     # Healthy
    ]
    
    field_assessment = risk_assessor.assess_field_risk(
        multiple_predictions,
        class_names
    )
    
    print(f"\nField Risk Level: {field_assessment['field_risk_level']}")
    print(f"Infection Rate: {field_assessment['infection_rate']*100:.1f}%")
    print(f"Total Images: {field_assessment['total_images']}")
    print(f"Infected Images: {field_assessment['infected_images']}")
    print(f"Disease Distribution: {field_assessment['disease_distribution']}")
    print(f"\nRecommendation: {field_assessment['recommendation']}")


if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("Crop Disease Detection - Example Usage")
    print("=" * 60)
    
    # Run examples
    example_data_loading()
    example_risk_assessment()
    example_disease_detection()
    
    print("\n" + "=" * 60)
    print("Examples completed!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Train the model: python train.py")
    print("2. Run the dashboard: streamlit run dashboard.py")
    print("=" * 60)

