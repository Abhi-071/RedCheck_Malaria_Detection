import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image

# Load trained model
model = load_model("malaria_cnn.h5")

IMG_SIZE = 64

def predict_image(image_path):
    # Load image
    img = Image.open(image_path).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img = np.array(img)

    # Normalize
    img = img.astype("float32") / 255.0

    # Add batch dimension
    img = np.reshape(img, (1, IMG_SIZE, IMG_SIZE, 3))

    # Predict
    prediction = model.predict(img, verbose=0)

    parasitized_prob = float(prediction[0][0])   # Class 0
    uninfected_prob  = float(prediction[0][1])   # Class 1

    if parasitized_prob > uninfected_prob:
        diagnosis  = "Malaria Detected"
        confidence = parasitized_prob
    else:
        diagnosis  = "No Malaria Detected"
        confidence = uninfected_prob

    return diagnosis, confidence, parasitized_prob, uninfected_prob


# Run directly from terminal
if __name__ == "__main__":
    import sys
    image_path = sys.argv[1] if len(sys.argv) > 1 else "sample1.jpg"
    diagnosis, confidence, p_prob, u_prob = predict_image(image_path)
    print(f"Parasitized Probability : {p_prob*100:.2f}%")
    print(f"Uninfected  Probability : {u_prob*100:.2f}%")
    print(f"Diagnosis               : {diagnosis} ({confidence*100:.2f}%)")