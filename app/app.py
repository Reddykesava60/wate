import streamlit as st
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
from PIL import Image
import io
import requests

# -----------------------------
# PAGE CONFIGURATION
# -----------------------------
st.set_page_config(
    page_title="Water Pollution Detection App 🌊",
    page_icon="💧",
    layout="wide"
)

# -----------------------------
# CUSTOM BACKGROUND & STYLE
# -----------------------------
page_bg = f"""
<style>
[data-testid="stAppViewContainer"] {{
    background-image: linear-gradient(rgba(0, 0, 0, 0.5), rgba(0, 0, 0, 0.5)),
                      url("https://images.unsplash.com/photo-1507525428034-b723cf961d3e");
    background-size: cover;
    background-position: center;
    background-attachment: fixed;
}}
[data-testid="stHeader"] {{ background: rgba(0,0,0,0); }}
h1, h2, h3, h4, h5, h6, p, div, span {{
    color: #f0f0f0 !important;
    text-shadow: 1px 1px 3px rgba(0,0,0,0.7);
}}
.stButton>button {{
    background: linear-gradient(135deg, #1f77b4, #4a90e2);
    color: white;
    border-radius: 12px;
    font-size: 16px;
    padding: 0.6em 1.4em;
    font-weight: bold;
    box-shadow: 2px 2px 8px rgba(0,0,0,0.3);
    transition: all 0.3s ease;
}}
.stButton>button:hover {{
    background: linear-gradient(135deg, #105080, #3a70b0);
    color: #fff;
    transform: translateY(-2px);
    box-shadow: 4px 4px 12px rgba(0,0,0,0.4);
}}
[data-testid="stSidebar"] {{
    background-color: rgba(30,30,30,0.85);
    color: white;
}}
</style>
"""
st.markdown(page_bg, unsafe_allow_html=True)

# -----------------------------
# SIDEBAR CONTENT
# -----------------------------
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/728/728093.png", width=120)
st.sidebar.title("🌍 Project Info")
st.sidebar.write("""
### Intelligent Water Pollution Detection System
This AI-powered system uses a **Convolutional Neural Network (CNN)** to analyze water images and classify whether the water is **Clean** or **Polluted**.

**Steps to use:**
1. Upload a water image below or enter an image URL.
2. Wait for the prediction to appear automatically.
""")
st.sidebar.write("---")
st.sidebar.write("📘 **Technology:** TensorFlow, Streamlit, CNN")
st.sidebar.write("🌐 **Goal:** Promote sustainable water monitoring.")

# -----------------------------
# LOAD MODEL
# -----------------------------
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("model/water_pollution_cnn.h5")
    return model

model = load_model()
class_labels = ['Clean-samples', 'Polluted-samples']

# -----------------------------
# MAIN APP
# -----------------------------
st.title("💧 Water Pollution Detection System")
st.markdown("### Upload a water image or provide an image URL to check its quality.")

uploaded_file = st.file_uploader("📸 Upload a local image (jpg/png)", type=["jpg", "jpeg", "png"])
image_url = st.text_input("Or enter image URL:")

image_data = None

# --- Load image from local file ---
if uploaded_file:
    try:
        image_bytes = uploaded_file.read()
        image_data = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    except Exception as e:
        st.error(f"❌ Could not process uploaded file: {e}")

# --- Load image from URL ---
elif image_url:
    try:
        response = requests.get(image_url)
        image_data = Image.open(io.BytesIO(response.content)).convert('RGB')
    except Exception as e:
        st.error(f"❌ Could not load image from URL: {e}")

# --- Display and predict automatically ---
if image_data:
    col1, col2 = st.columns([1, 2])
    with col1:
        st.image(image_data, caption="Selected Image", use_container_width=True)
    with col2:
        st.write("#### 🧠 Model Prediction")
        with st.spinner("Analyzing image... Please wait ⏳"):
            img = image_data.resize((224, 224))
            img_array = image.img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0) / 255.0

            prediction = model.predict(img_array)
            predicted_index = np.argmax(prediction)
            predicted_label = class_labels[predicted_index]
            confidence = float(np.max(prediction)) * 100

            st.success(f"✅ **Prediction:** {predicted_label.replace('-', ' ')}")
            st.progress(int(confidence))
            st.write(f"**Confidence:** {confidence:.2f}%")

            if predicted_label == 'Polluted-samples':
                st.warning("⚠️ The water appears **POLLUTED**. Immediate attention is required.")
            else:
                st.balloons()
                st.info("💧 The water appears **CLEAN** and safe.")

st.write("---")

# -----------------------------
# FOOTER
# -----------------------------
st.markdown("""
<hr>
<center>
<b>🌿 Water Pollution Detection | Built with ❤️ using Streamlit & TensorFlow</b>
</center>
""", unsafe_allow_html=True)
