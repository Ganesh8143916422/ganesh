"""
Risk Assessment Module for Crop Disease
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import json


class DiseaseRiskAssessment:
    """Class for assessing disease risk based on predictions and environmental factors"""
    
    def __init__(self):
        """Initialize risk assessment system"""
        self.disease_severity_levels = {
            'Low': 0.3,
            'Medium': 0.6,
            'High': 0.8,
            'Critical': 0.95
        }
        
        # Disease information database
        self.disease_info = self._load_disease_info()
        
    def _load_disease_info(self):
        """Load disease information database"""
        disease_info = {
            'Apple___Apple_scab': {
                'severity': 'Medium',
                'spread_rate': 'Moderate',
                'treatment': 'Fungicides, Pruning',
                'prevention': 'Proper spacing, Resistant varieties',
                'economic_impact': 'Medium'
            },
            'Apple___Black_rot': {
                'severity': 'High',
                'spread_rate': 'Fast',
                'treatment': 'Fungicides, Sanitation',
                'prevention': 'Remove infected fruit, Pruning',
                'economic_impact': 'High'
            },
            'Apple___Cedar_apple_rust': {
                'severity': 'Medium',
                'spread_rate': 'Moderate',
                'treatment': 'Fungicides',
                'prevention': 'Remove cedar trees nearby',
                'economic_impact': 'Medium'
            },
            'Corn_(maize)___Common_rust_': {
                'severity': 'Medium',
                'spread_rate': 'Moderate',
                'treatment': 'Fungicides',
                'prevention': 'Resistant varieties, Crop rotation',
                'economic_impact': 'Medium'
            },
            'Corn_(maize)___Northern_Leaf_Blight': {
                'severity': 'High',
                'spread_rate': 'Fast',
                'treatment': 'Fungicides',
                'prevention': 'Resistant varieties, Tillage',
                'economic_impact': 'High'
            },
            'Grape___Black_rot': {
                'severity': 'High',
                'spread_rate': 'Fast',
                'treatment': 'Fungicides',
                'prevention': 'Proper pruning, Sanitation',
                'economic_impact': 'High'
            },
            'Potato___Early_blight': {
                'severity': 'Medium',
                'spread_rate': 'Moderate',
                'treatment': 'Fungicides',
                'prevention': 'Crop rotation, Resistant varieties',
                'economic_impact': 'Medium'
            },
            'Potato___Late_blight': {
                'severity': 'Critical',
                'spread_rate': 'Very Fast',
                'treatment': 'Fungicides (urgent)',
                'prevention': 'Resistant varieties, Proper spacing',
                'economic_impact': 'Critical'
            },
            'Tomato___Bacterial_spot': {
                'severity': 'High',
                'spread_rate': 'Fast',
                'treatment': 'Copper-based bactericides',
                'prevention': 'Disease-free seeds, Sanitation',
                'economic_impact': 'High'
            },
            'Tomato___Early_blight': {
                'severity': 'Medium',
                'spread_rate': 'Moderate',
                'treatment': 'Fungicides',
                'prevention': 'Crop rotation, Proper spacing',
                'economic_impact': 'Medium'
            },
            'Tomato___Late_blight': {
                'severity': 'Critical',
                'spread_rate': 'Very Fast',
                'treatment': 'Fungicides (urgent)',
                'prevention': 'Resistant varieties, Proper irrigation',
                'economic_impact': 'Critical'
            },
            'Tomato___Leaf_Mold': {
                'severity': 'Medium',
                'spread_rate': 'Moderate',
                'treatment': 'Fungicides',
                'prevention': 'Proper ventilation, Reduce humidity',
                'economic_impact': 'Medium'
            },
            'Tomato___Septoria_leaf_spot': {
                'severity': 'Medium',
                'spread_rate': 'Moderate',
                'treatment': 'Fungicides',
                'prevention': 'Crop rotation, Sanitation',
                'economic_impact': 'Medium'
            },
            'Tomato___Spider_mites Two-spotted_spider_mite': {
                'severity': 'Medium',
                'spread_rate': 'Moderate',
                'treatment': 'Miticides, Predatory mites',
                'prevention': 'Proper irrigation, Beneficial insects',
                'economic_impact': 'Medium'
            },
            'Tomato___Target_Spot': {
                'severity': 'Medium',
                'spread_rate': 'Moderate',
                'treatment': 'Fungicides',
                'prevention': 'Crop rotation, Sanitation',
                'economic_impact': 'Medium'
            },
            'Tomato___Tomato_mosaic_virus': {
                'severity': 'High',
                'spread_rate': 'Fast',
                'treatment': 'No cure, Remove infected plants',
                'prevention': 'Disease-free seeds, Sanitation',
                'economic_impact': 'High'
            },
            'Tomato___Tomato_Yellow_Leaf_Curl_Virus': {
                'severity': 'High',
                'spread_rate': 'Fast',
                'treatment': 'No cure, Remove infected plants',
                'prevention': 'Resistant varieties, Whitefly control',
                'economic_impact': 'High'
            }
        }
        
        # Add healthy class
        disease_info['Healthy'] = {
            'severity': 'None',
            'spread_rate': 'N/A',
            'treatment': 'N/A',
            'prevention': 'Maintain good practices',
            'economic_impact': 'None'
        }
        
        return disease_info
    
    def calculate_risk_score(self, predictions, class_names, confidence_threshold=0.5):
        """
        Calculate risk score based on predictions
        
        Args:
            predictions: Model predictions (probabilities)
            class_names: List of class names
            confidence_threshold: Minimum confidence to consider a disease
            
        Returns:
            Dictionary with risk assessment results
        """
        # Get top prediction
        top_idx = np.argmax(predictions)
        top_confidence = predictions[top_idx]
        predicted_class = class_names[top_idx]
        
        # Check if healthy
        is_healthy = 'healthy' in predicted_class.lower() or predicted_class == 'Healthy'
        
        if is_healthy or top_confidence < confidence_threshold:
            return {
                'risk_level': 'Low',
                'risk_score': 0.1,
                'disease': 'None',
                'confidence': top_confidence,
                'recommendation': 'Continue monitoring. No immediate action required.',
                'urgency': 'Low'
            }
        
        # Get disease information
        disease_info = self.disease_info.get(predicted_class, {})
        severity = disease_info.get('severity', 'Medium')
        
        # Calculate risk score based on confidence and severity
        base_score = self.disease_severity_levels.get(severity, 0.5)
        confidence_weight = top_confidence
        risk_score = base_score * confidence_weight
        
        # Determine risk level
        if risk_score >= 0.8:
            risk_level = 'Critical'
            urgency = 'Immediate'
            recommendation = f'URGENT: {predicted_class} detected with high confidence. Take immediate action.'
        elif risk_score >= 0.6:
            risk_level = 'High'
            urgency = 'High'
            recommendation = f'HIGH RISK: {predicted_class} detected. Implement treatment measures.'
        elif risk_score >= 0.4:
            risk_level = 'Medium'
            urgency = 'Medium'
            recommendation = f'MEDIUM RISK: {predicted_class} detected. Monitor closely and prepare treatment.'
        else:
            risk_level = 'Low'
            urgency = 'Low'
            recommendation = f'LOW RISK: Possible {predicted_class}. Continue monitoring.'
        
        return {
            'risk_level': risk_level,
            'risk_score': float(risk_score),
            'disease': predicted_class,
            'confidence': float(top_confidence),
            'severity': severity,
            'spread_rate': disease_info.get('spread_rate', 'Unknown'),
            'treatment': disease_info.get('treatment', 'Consult agricultural expert'),
            'prevention': disease_info.get('prevention', 'Follow best practices'),
            'economic_impact': disease_info.get('economic_impact', 'Unknown'),
            'recommendation': recommendation,
            'urgency': urgency,
            'all_predictions': {
                class_names[i]: float(pred) 
                for i, pred in enumerate(predictions) 
                if pred > 0.01
            }
        }
    
    def assess_field_risk(self, multiple_predictions, class_names):
        """
        Assess risk for multiple images from a field
        
        Args:
            multiple_predictions: List of prediction arrays
            class_names: List of class names
            
        Returns:
            Field-level risk assessment
        """
        disease_counts = {}
        total_confidence = {}
        
        for pred in multiple_predictions:
            top_idx = np.argmax(pred)
            top_confidence = pred[top_idx]
            predicted_class = class_names[top_idx]
            
            if 'healthy' not in predicted_class.lower():
                disease_counts[predicted_class] = disease_counts.get(predicted_class, 0) + 1
                if predicted_class not in total_confidence:
                    total_confidence[predicted_class] = []
                total_confidence[predicted_class].append(top_confidence)
        
        # Calculate field risk
        total_images = len(multiple_predictions)
        infected_images = sum(disease_counts.values())
        infection_rate = infected_images / total_images if total_images > 0 else 0
        
        # Determine field risk level
        if infection_rate >= 0.5:
            field_risk = 'Critical'
        elif infection_rate >= 0.3:
            field_risk = 'High'
        elif infection_rate >= 0.1:
            field_risk = 'Medium'
        else:
            field_risk = 'Low'
        
        return {
            'field_risk_level': field_risk,
            'infection_rate': float(infection_rate),
            'total_images': total_images,
            'infected_images': infected_images,
            'disease_distribution': disease_counts,
            'average_confidence': {
                disease: float(np.mean(confidences))
                for disease, confidences in total_confidence.items()
            },
            'recommendation': self._get_field_recommendation(field_risk, infection_rate)
        }
    
    def _get_field_recommendation(self, risk_level, infection_rate):
        """Get recommendation based on field risk"""
        if risk_level == 'Critical':
            return f'CRITICAL: {infection_rate*100:.1f}% of field shows disease. Immediate action required across entire field.'
        elif risk_level == 'High':
            return f'HIGH RISK: {infection_rate*100:.1f}% infection rate. Implement treatment program immediately.'
        elif risk_level == 'Medium':
            return f'MEDIUM RISK: {infection_rate*100:.1f}% infection detected. Monitor closely and treat affected areas.'
        else:
            return f'LOW RISK: {infection_rate*100:.1f}% infection rate. Continue regular monitoring.'
    
    def get_disease_info(self, disease_name):
        """Get detailed information about a specific disease"""
        return self.disease_info.get(disease_name, {})

