import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
from PIL import Image
import pickle
import cv2

# Set Streamlit page config
st.set_page_config(page_title="Soil Health Predictor", layout="wide")

# Load model and encoders
@st.cache_resource
def load_assets():
    model = tf.keras.models.load_model("models/soil_model_best.keras")
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('fert_encoder.pkl', 'rb') as f:
        fert_encoder = pickle.load(f)
    with open('crop_encoder.pkl', 'rb') as f:
        crop_encoder = pickle.load(f)
    return model, scaler, fert_encoder, crop_encoder

def get_gradcam(img_array, num_array, model, layer_name="out_relu"):
    try:
        # Create a model that maps the inputs to the activations of the last conv layer as well as the output predictions
        # Note: In MobileNetV2 built via functional API, 'out_relu' is usually the last conv layer
        grad_model = tf.keras.models.Model(
            inputs=model.inputs, 
            outputs=[model.get_layer(layer_name).output, model.output]
        )
        
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model([img_array, num_array])
            # We will use the crop output for explanation
            crop_predictions = predictions[1]
            pred_index = tf.argmax(crop_predictions[0])
            loss = crop_predictions[:, pred_index]

        grads = tape.gradient(loss, conv_outputs)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_outputs = conv_outputs[0]
        
        # Multiply each channel in the feature map array by "how important this channel is"
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
        return heatmap.numpy()
    except Exception as e:
        print(f"GradCAM could not be computed: {e}")
        return None

try:
    model, scaler, fert_encoder, crop_encoder = load_assets()
except Exception as e:
    st.error(f"Error loading assets. Did you run train.py? Error: {e}")
    st.stop()

st.title("🌱 Soil Health Predictor")
st.markdown("A Multimodal Deep Learning Application for predicting Soil Fertility and Crop Suitability.")

col1, col2 = st.columns([1, 2])

with col1:
    st.header("Numerical Inputs")
    ph = st.slider("pH Level", 0.0, 14.0, 6.5)
    moisture = st.slider("Moisture (%)", 0.0, 100.0, 30.0)
    nitrogen = st.number_input("Nitrogen (N)", 0, 200, 50)
    phosphorus = st.number_input("Phosphorus (P)", 0, 200, 30)
    potassium = st.number_input("Potassium (K)", 0, 200, 40)
    
    st.subheader("Weather Details")
    temperature = st.slider("Temperature (°C)", 0.0, 50.0, 25.0)
    rainfall = st.slider("Rainfall (mm)", 0.0, 500.0, 100.0)

with col2:
    st.header("Image Input")
    uploaded_file = st.file_uploader("Upload Soil Image", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image", width=300)

if st.button("Predict Soil Health & Crop"):
    if uploaded_file is None:
        st.warning("Please upload an image first.")
    else:
        with st.spinner("Processing..."):
            # Prepare Image
            img = image.resize((224, 224))
            img_array = np.array(img, dtype=np.float32) / 255.0
            img_batch = np.expand_dims(img_array, axis=0)
            
            # Prepare Numerical Features
            num_features = pd.DataFrame([{
                'pH': ph, 'Moisture': moisture, 'N': nitrogen, 'P': phosphorus, 
                'K': potassium, 'Temperature': temperature, 'Rainfall': rainfall
            }])
            num_scaled = scaler.transform(num_features)
            
            # Predict
            fert_pred, crop_pred = model.predict([img_batch, num_scaled])
            
            fert_idx = np.argmax(fert_pred[0])
            crop_idx = np.argmax(crop_pred[0])
            
            fert_result = fert_encoder.inverse_transform([fert_idx])[0]
            crop_result = crop_encoder.inverse_transform([crop_idx])[0]
            
            st.success("Prediction Complete!")
            
            res_col1, res_col2 = st.columns(2)
            with res_col1:
                st.metric(label="Predicted Fertility", value=fert_result, delta=f"{np.max(fert_pred[0])*100:.1f}% Confidence")
            with res_col2:
                st.metric(label="Recommended Crop", value=crop_result, delta=f"{np.max(crop_pred[0])*100:.1f}% Confidence")
            
            # Explainable AI (Grad-CAM)
            st.subheader("Explainable AI: Feature Highlight")
            st.info("The heatmap below highlights the areas of the soil image that most strongly influenced the model's prediction for the crop.")
            
            heatmap = get_gradcam(img_batch, num_scaled, model)
            if heatmap is not None:
                heatmap = cv2.resize(heatmap, (image.width, image.height))
                heatmap = np.uint8(255 * heatmap)
                heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
                
                original_img = np.array(image)
                superimposed_img = cv2.addWeighted(original_img, 0.6, heatmap, 0.4, 0)
                st.image(superimposed_img, caption="Grad-CAM Heatmap", width=300)
            else:
                st.warning("Grad-CAM visualization is not available for this model architecture configuration.")
