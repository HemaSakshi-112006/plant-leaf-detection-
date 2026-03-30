import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image

# ---------------- PAGE CONFIG (MUST BE FIRST) ----------------
st.set_page_config(page_title="Plant Disease Detection", layout="centered")

# ---------------- CUSTOM CSS & FONT ----------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600&display=swap');

* {
    font-family: 'Poppins', sans-serif;
}

.card {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    box-shadow: 0px 4px 10px rgba(0,0,0,0.1);
    margin-bottom: 20px;
}
</style>
""", unsafe_allow_html=True)
st.markdown("""
<style>
.stApp {
    background-image: url("https://images.unsplash.com/photo-1501004318641-b39e6451bec6");
    background-size: cover;
    background-attachment: fixed;
}
</style>
""", unsafe_allow_html=True)

# ---------------- IMPORT DISEASE INFO ----------------
from disease_info import disease_info

# ---------------- CLASS NAMES ----------------
CLASS_NAMES = [
    'Bell Pepper-bacterial spot', 'Bell Pepper-healthy',
    'Cassava-Bacterial Blight (CBB)', 'Cassava-Brown Streak Disease (CBSD)',
    'Cassava-Green Mottle (CGM)', 'Cassava-Healthy',
    'Cassava-Mosaic Disease (CMD)',
    'Corn-cercospora leaf spot gray leaf spot', 'Corn-common rust',
    'Corn-healthy', 'Corn-northern leaf blight',
    'Grape-black rot', 'Grape-esca (black measles)', 'Grape-healthy',
    'Grape-leaf blight (isariopsis leaf spot)',
    'Mango-Anthracnose Fungal Leaf Disease', 'Mango-Healthy Leaf',
    'Mango-Rust Leaf Disease',
    'Potato-early blight', 'Potato-healthy', 'Potato-late blight',
    'Rice-BrownSpot', 'Rice-Healthy', 'Rice-Hispa', 'Rice-LeafBlast',
    'Rose-Healthy Leaf', 'Rose-Rust', 'Rose-sawfly slug',
    'Tomato-bacterial spot', 'Tomato-early blight', 'Tomato-healthy',
    'Tomato-late blight', 'Tomato-leaf mold', 'Tomato-mosaic virus',
    'Tomato-septoria leaf spot',
    'Tomato-spider mites two-spotted spider mite',
    'Tomato-target spot', 'Tomato-yellow leaf curl virus'
]

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("model.h5")

model = load_model()

# ---------------- SIDEBAR NAVIGATION ----------------
st.sidebar.title("🌿 Plant Disease App")

page = st.sidebar.radio(
    "Navigation",
    ["🏠 Home", "📤 Upload & Predict", "📜 Prediction History"]
)

# ---------------- SESSION STATE FOR HISTORY ----------------
if "history" not in st.session_state:
    st.session_state.history = []

# ========================= HOME PAGE =========================
if page == "🏠 Home":
    st.markdown("""
    <div class="card">
    <h2>🌿 Plant Leaf Disease Detection System</h2>
    <p>
    This AI-powered web application uses deep learning to identify plant leaf
    diseases from images. It helps farmers and agriculturists take early action
    by providing disease details, symptoms, precautions, and treatment methods.
    </p>
    </div>
    """, unsafe_allow_html=True)

# ===================== UPLOAD & PREDICT =====================
if page == "📤 Upload & Predict":

    st.title("🌿 Plant Leaf Disease Detection")
    st.write("Upload an image or capture using camera to detect plant diseases")

    option = st.radio(
        "Choose input method:",
        ["📤 Upload Image", "📸 Camera Capture"]
    )

    image = None

    if option == "📤 Upload Image":
        uploaded_file = st.file_uploader(
            "Upload leaf image",
            type=["jpg", "jpeg", "png"]
        )
        if uploaded_file:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption="Uploaded Image")

    if option == "📸 Camera Capture":
        camera_file = st.camera_input("Capture leaf image")
        if camera_file:
            image = Image.open(camera_file).convert("RGB")
            st.image(image, caption="Captured Image")

    if image is not None and st.button("🔍 Predict Disease"):

        with st.spinner("🧠 Analyzing leaf image..."):
            img_array = np.array(image)
            img_array = cv2.resize(img_array, (256, 256))
            img_array = img_array / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            predictions = model.predict(img_array)
            index = np.argmax(predictions[0])
            confidence = predictions[0][index] * 100

            full_name = CLASS_NAMES[index]
            plant, disease = full_name.split("-", 1)

            status = "Healthy ✅" if "healthy" in disease.lower() else "Diseased ⚠"

        # ---------------- RESULT CARD ----------------

        st.subheader("🧪 Prediction Result")
        st.write(f"🌱 **Plant:** {plant}")
        st.write(f"🦠 **Disease:** {disease}")
        st.write(f"📊 **Status:** {status}")

        st.progress(int(confidence))
        st.write(f"**Confidence:** {confidence:.2f}%")

        # Confidence warning
        if confidence < 70:
            st.warning("⚠ Low confidence prediction. Please upload a clearer image.")

        # Severity level
        if confidence > 90:
            severity = "Severe"
        elif confidence > 75:
            severity = "Moderate"
        else:
            severity = "Mild"

        st.write(f"📈 **Severity Level:** {severity}")
        if st.button("📊 View Detailed Analysis"):
          st.session_state["show_graphs"] = True

        # Save history
        st.session_state.history.append({
            "Plant": plant,
            "Disease": disease,
            "Confidence": f"{confidence:.2f}%"
        })

        # Download report
        report = f"""
Plant: {plant}
Disease: {disease}
Status: {status}
Confidence: {confidence:.2f}%
Severity: {severity}
"""
        st.download_button("📄 Download Report", report, file_name="disease_report.txt")


        # ---------------- DISEASE INFORMATION ----------------
        if "healthy" not in disease.lower() and disease in disease_info:
            st.subheader("📘 Disease Information")

            with st.expander("📄 Description"):
                st.write(disease_info[disease]["description"])

            with st.expander("⚠ Symptoms"):
                st.write(disease_info[disease]["symptoms"])

            with st.expander("🛡 Precautions"):
                st.write(disease_info[disease]["precautions"])

            with st.expander("💊 Treatment"):
                st.write(disease_info[disease]["treatment"])

            with st.expander("🧬 Cause & Transmission"):
                st.write("**Causing Agent:**", disease_info[disease]["pathogen"])
                st.write("**Mode of Transmission:**", disease_info[disease]["mode_of_transmission"])

# =================== PREDICTION HISTORY ===================
if page == "📜 Prediction History":
    st.subheader("📜 Prediction History")

    if st.session_state.history:
        st.table(st.session_state.history)
    else:
        st.info("No predictions made yet.")

# ---------------- FOOTER ----------------
st.markdown("---")
st.markdown(
    "© 2025 Plant Disease Detection System | Built with ❤️ by **Hema Sakshi S & Team**"
)
