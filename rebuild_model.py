from tensorflow import keras

# Load old model safely
model = keras.models.load_model(
    "models/final_model.h5",
    compile=False
)

# Save again in clean format
model.save("models/final_model_fixed.h5")

print("✅ Model rebuilt successfully")