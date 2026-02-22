# 🌱 Crop Disease Risk Assessment and Leaf Disease Detection

A comprehensive machine learning system for detecting plant diseases from leaf images and assessing crop disease risk. Built with TensorFlow/Keras and Streamlit.

## Features

- 🔍 **Disease Detection**: Upload leaf images to detect various plant diseases
- 📈 **Risk Assessment**: Assess field-level disease risk from multiple images
- 📚 **Disease Database**: Comprehensive information about different diseases
- 📊 **Analytics Dashboard**: View prediction history and analytics
- 🤖 **Multiple Model Support**: EfficientNet, MobileNet, ResNet, or custom CNN

## Dataset

This project uses the PlantVillage dataset, which contains images of various crops and their diseases:
- Apple (Apple scab, Black rot, Cedar apple rust)
- Corn/Maize (Common rust, Northern Leaf Blight, Cercospora leaf spot)
- Grape (Black rot, Esca, Leaf blight)
- Potato (Early blight, Late blight)
- Tomato (Multiple diseases including Bacterial spot, Early blight, Late blight, etc.)
- And many more...

## Installation

1. Clone the repository or navigate to the project directory

2. Install required packages:
```bash
pip install -r requirements.txt
```

## Usage

### 1. Train the Model

First, train the model on the PlantVillage dataset:

```bash
python train.py --data_dir "plantvillage dataset/color" --epochs 30 --batch_size 32
```

**Training Options:**
- `--data_dir`: Path to dataset directory (default: "plantvillage dataset/color")
- `--img_size`: Image size as height width (default: 224 224)
- `--model_type`: Model type - efficientnet, mobilenet, resnet, or custom (default: efficientnet)
- `--epochs`: Number of training epochs (default: 30)
- `--batch_size`: Batch size (default: 32)
- `--max_samples`: Maximum samples per class (default: None for all)
- `--learning_rate`: Learning rate (default: 0.001)
- `--fine_tune`: Enable fine-tuning after initial training

**Example:**
```bash
# Train with EfficientNet (recommended)
python train.py --model_type efficientnet --epochs 30

# Train with MobileNet (faster, smaller)
python train.py --model_type mobilenet --epochs 25

# Train with custom CNN
python train.py --model_type custom --epochs 40

# Train with fine-tuning
python train.py --model_type efficientnet --epochs 20 --fine_tune
```

### 2. Run the Dashboard

After training, launch the Streamlit dashboard:

```bash
streamlit run dashboard.py
```

The dashboard will open in your browser at `http://localhost:8501`

## Project Structure

```
.
├── data_loader.py          # Data loading and preprocessing
├── model.py                # CNN model definitions
├── risk_assessment.py      # Risk assessment module
├── train.py                # Training script
├── dashboard.py            # Streamlit dashboard
├── requirements.txt        # Python dependencies
├── README.md              # This file
├── models/                # Saved models (created after training)
│   ├── final_model.h5
│   ├── best_model.h5
│   └── class_names.json
└── plantvillage dataset/  # Dataset directory
    ├── color/            # Color images
    ├── grayscale/        # Grayscale images
    └── segmented/        # Segmented images
```

## Dashboard Features

### 🔍 Disease Detection
- Upload a single leaf image
- Get instant disease detection with confidence scores
- View top 5 predictions
- See treatment and prevention recommendations

### 📈 Risk Assessment
- Upload multiple images from your field
- Get field-level risk assessment
- View disease distribution across the field
- Receive actionable recommendations

### 📚 Disease Database
- Browse comprehensive disease information
- Search for specific diseases
- View severity, spread rate, treatment, and prevention methods

### 📊 Analytics
- View prediction history
- See risk level distribution
- Track detection statistics
- Monitor confidence scores over time

## Model Architecture

The system supports multiple model architectures:

1. **EfficientNet-B0** (Recommended): Best balance of accuracy and efficiency
2. **MobileNet-V2**: Faster inference, smaller model size
3. **ResNet-50**: High accuracy, larger model
4. **Custom CNN**: Lightweight custom architecture

All models use transfer learning from ImageNet weights and are fine-tuned on the PlantVillage dataset.

## Risk Assessment

The risk assessment module evaluates:
- **Disease Confidence**: Model prediction confidence
- **Disease Severity**: Inherent severity of the detected disease
- **Spread Rate**: How quickly the disease spreads
- **Economic Impact**: Potential economic consequences

Risk levels:
- 🚨 **Critical**: Immediate action required
- ⚠️ **High**: Implement treatment measures
- ⚡ **Medium**: Monitor closely and prepare treatment
- ✅ **Low**: Continue monitoring

## Performance

Model performance varies by architecture:
- EfficientNet-B0: ~95-98% accuracy
- MobileNet-V2: ~92-95% accuracy
- ResNet-50: ~94-97% accuracy
- Custom CNN: ~85-90% accuracy

*Note: Actual performance depends on training configuration and dataset size*

## Requirements

- Python 3.8+
- TensorFlow 2.13+
- Streamlit 1.28+
- See `requirements.txt` for full list

## Troubleshooting

### Model not found error
- Ensure you've trained the model first using `train.py`
- Check that `models/final_model.h5` exists

### Out of memory errors
- Reduce batch size: `--batch_size 16`
- Limit samples per class: `--max_samples 500`
- Use smaller model: `--model_type mobilenet`

### Slow training
- Use GPU if available (TensorFlow will automatically detect)
- Reduce image size: `--img_size 128 128`
- Use fewer epochs for initial testing

## Future Enhancements

- [ ] Real-time camera integration
- [ ] Mobile app version
- [ ] Weather-based risk prediction
- [ ] Multi-language support
- [ ] Export reports (PDF)
- [ ] Integration with agricultural APIs

## License

This project is for educational and research purposes. The PlantVillage dataset is publicly available for research use.

## Acknowledgments

- PlantVillage dataset creators
- TensorFlow/Keras team
- Streamlit team

## Contact

For questions or issues, please open an issue on the repository.

---

**Happy Farming! 🌾**

