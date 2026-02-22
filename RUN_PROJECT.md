# 🚀 How to Run the Project

## Step-by-Step Guide

### Step 1: Install Dependencies

Open PowerShell or Command Prompt in the project directory and run:

```bash
pip install -r requirements.txt
```

**Note:** If you encounter any issues, you can install packages individually:
```bash
pip install tensorflow keras numpy pandas pillow scikit-learn streamlit matplotlib seaborn opencv-python plotly joblib
```

### Step 2: Train the Model

You have two options:

#### Option A: Quick Start (Recommended for first-time users)
This trains a smaller model quickly for testing:
```bash
python quick_start.py
```
*This will take 10-30 minutes depending on your system*

#### Option B: Full Training (Better accuracy)
This trains with the full dataset:
```bash
python train.py --model_type efficientnet --epochs 30 --batch_size 32
```
*This will take several hours depending on your system and dataset size*

**Training Options:**
- `--model_type`: Choose `efficientnet` (best), `mobilenet` (faster), `resnet`, or `custom`
- `--epochs`: Number of training epochs (default: 30)
- `--batch_size`: Batch size (default: 32, reduce to 16 if you get memory errors)
- `--max_samples`: Limit samples per class (e.g., `--max_samples 500` for faster training)
- `--data_dir`: Path to dataset (default: "plantvillage dataset/color")

**Example commands:**
```bash
# Fast training with MobileNet
python train.py --model_type mobilenet --epochs 20 --batch_size 16 --max_samples 200

# Full training with EfficientNet
python train.py --model_type efficientnet --epochs 30 --batch_size 32

# Custom CNN (no transfer learning)
python train.py --model_type custom --epochs 40 --batch_size 32
```

### Step 3: Run the Dashboard

After training is complete, launch the Streamlit dashboard:

```bash
streamlit run dashboard.py
```

The dashboard will automatically open in your browser at `http://localhost:8501`

If it doesn't open automatically, copy the URL shown in the terminal.

## Troubleshooting

### Issue: "Model not found" error
**Solution:** Make sure you've completed Step 2 (training) first. The model should be saved in the `models/` folder.

### Issue: Out of Memory errors during training
**Solutions:**
- Reduce batch size: `--batch_size 16` or `--batch_size 8`
- Limit samples: `--max_samples 200`
- Use smaller model: `--model_type mobilenet`
- Reduce image size: `--img_size 128 128`

### Issue: Training is too slow
**Solutions:**
- Use GPU if available (TensorFlow will detect automatically)
- Use MobileNet instead: `--model_type mobilenet`
- Reduce epochs: `--epochs 10`
- Limit samples: `--max_samples 100`

### Issue: Module not found errors
**Solution:** Make sure all dependencies are installed:
```bash
pip install -r requirements.txt
```

### Issue: Streamlit not opening
**Solution:** Manually open `http://localhost:8501` in your browser

## Quick Test

To verify everything works, run:
```bash
python example_usage.py
```

This will test the modules without requiring a trained model.

## Project Structure After Training

After training, your project should have:
```
.
├── models/
│   ├── final_model.h5          # Trained model
│   ├── best_model.h5           # Best model checkpoint
│   └── class_names.json        # Class names mapping
├── data_loader.py
├── model.py
├── risk_assessment.py
├── train.py
├── dashboard.py
└── ...
```

## Using the Dashboard

1. **Disease Detection Tab:**
   - Upload a single leaf image
   - Click "Analyze Image"
   - View detection results and recommendations

2. **Risk Assessment Tab:**
   - Upload multiple images from your field
   - Click "Assess Field Risk"
   - View field-level risk analysis

3. **Disease Database Tab:**
   - Browse disease information
   - Search for specific diseases
   - View treatment and prevention methods

4. **Analytics Tab:**
   - View prediction history
   - See statistics and trends
   - Monitor detection performance

## Next Steps

- Train with more epochs for better accuracy
- Try different model architectures
- Upload your own images for testing
- Explore the risk assessment features

## Need Help?

Check the main README.md for more detailed information about the project.

