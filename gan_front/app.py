import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image

# Load models
@st.cache_resource
def load_models():

   gan_model = load_model("D:\C_p_DS\gan_front\ganprintr_model95.h5", compile=False)
   dna_model = load_model("D:\C_p_DS\gan_front\dna_model.h5", compile=False)

   return gan_model, dna_model

gan_model, dna_model = load_models()

# Preprocess uploaded image
def preprocess_image(img, target_size=(128, 128)):
    img = img.resize(target_size)
    img_array = image.img_to_array(img) / 255.0
    return np.expand_dims(img_array, axis=0)

# Predict using both models
def predict(img):
    input_img = preprocess_image(img)

    pred_gan = gan_model.predict(input_img)[0][0]
    pred_dna = dna_model.predict(input_img)[0][0]

    threshold = 0.2
    label_gan = "Fake" if pred_gan > threshold else "Real"
    label_dna = "Fake" if pred_dna > threshold else "Real"

    fake_votes = sum([pred_gan > threshold, pred_dna > threshold])
    label_combined = "Fake" if fake_votes >= 1 else "Real"

    return {
        "GANPrintR": (pred_gan, label_gan),
        "DNA-GAN": (pred_dna, label_dna),
        "Combined": label_combined
    }

# Streamlit UI
st.title("🕵️‍♀️ GAN Forgery Detection App")

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "tif", "tiff"])

if uploaded_file is not None:
    image_data = Image.open(uploaded_file).convert("RGB")
    st.image(image_data, caption="Uploaded Image", use_column_width=True)

    with st.spinner("Analyzing..."):
        results = predict(image_data)

    st.markdown("### 🔍 Prediction Results")
    st.write(f"**GANPrintR**: {results['GANPrintR'][1]} (Score: {results['GANPrintR'][0]:.4f})")
    st.write(f"**DNA-GAN**: {results['DNA-GAN'][1]} (Score: {results['DNA-GAN'][0]:.4f})")
    st.write(f"**🧠 Combined Decision**: `{results['Combined']}`")
