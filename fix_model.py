from tensorflow import keras

# load old model (ignore compile)
model = keras.models.load_model("models/final_model.h5", compile=False)

# save again in compatible format
model.save("models/final_model_fixed.h5")

print("Model re-saved successfully")