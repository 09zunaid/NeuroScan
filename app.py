
import streamlit as st
import numpy as np
import cv2
import tensorflow as tf
from PIL import Image
import sys
import os

# Add scripts directory to path to import local modules
sys.path.append(os.path.join(os.path.dirname(__file__), 'scripts'))
import preprocessing
import unet_model

# Constants
MODEL_INPUT_SHAPE = (256, 256)
THRESHOLD = 0.5

@st.cache_resource
def load_model():
    """Load the U-Net model. Creates a fresh instance if no weights found."""
    # Build model architecture
    model = unet_model.build_unet(input_shape=(MODEL_INPUT_SHAPE[0], MODEL_INPUT_SHAPE[1], 1))
    
    # Compile (needed for some saving/loading scenarios, or just good practice)
    model.compile(optimizer='adam', loss=unet_model.dice_loss, metrics=[unet_model.dice_coef])
    
    # Try to load weights if they exist (placeholder for future training step)
    weights_path = 'model_weights.h5'
    if os.path.exists(weights_path):
        try:
            model.load_weights(weights_path)
            print("Loaded trained weights.")
        except Exception as e:
            st.warning(f"Could not load weights: {e}. Using random weights.")
    else:
        st.info("No trained weights found. Using random weights for demonstration.")
        
    return model

def predict_tumor(model, image_array):
    """Run inference on a single image."""
    # Preprocess
    # 1. Resize
    img_resized = preprocessing.resize_image(image_array, MODEL_INPUT_SHAPE)
    # 2. CLAHE (Expects uint8 0-255)
    img_clahe = preprocessing.apply_clahe(img_resized)
    # 3. Normalize to [0, 1] for model
    img_norm = preprocessing.normalize_to_01(img_clahe)
    
    # Expand dims for batch: (1, 256, 256, 1)
    input_tensor = np.expand_dims(img_norm, axis=0) # (1, 256, 256)
    input_tensor = np.expand_dims(input_tensor, axis=-1) # (1, 256, 256, 1)
    
    # Predict
    prediction = model.predict(input_tensor)
    pred_mask = prediction[0, :, :, 0] # (256, 256)
    
    return img_resized, img_clahe, pred_mask

def create_heatmap_overlay(original_gray, pred_mask, threshold=0.5):
    """Create a heatmap overlay on the original grayscale image."""
    # Convert mask to uint8 for heatmap
    heatmap = (pred_mask * 255).astype(np.uint8)
    heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    
    # Convert original to 3-channel
    original_rgb = cv2.cvtColor(original_gray, cv2.COLOR_GRAY2RGB)
    
    # Blend
    overlay = cv2.addWeighted(original_rgb, 0.7, heatmap_color, 0.3, 0)
    
    # Threshold contour overlay for clearer boundary
    binary_mask = (pred_mask > threshold).astype(np.uint8) * 255
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (0, 255, 0), 2)
    
    return overlay

def calculate_metrics(pred_mask, threshold=0.5):
    """Calculate confidence score and area."""
    # Mask of predicted tumor
    tumor_region = pred_mask > threshold
    tumor_pixels = np.sum(tumor_region)
    
    # Confidence: Mean probability in the predicted tumor region
    if tumor_pixels > 0:
        confidence_score = np.mean(pred_mask[tumor_region])
    else:
        # If no tumor predicted, confidence is effectively 0 for "tumor presence" 
        # or we could say confidence in "no tumor" is high. 
        # Detailed logic varies, here we return max prob as a proxy or 0.
        confidence_score = np.max(pred_mask)
        
    return confidence_score, tumor_pixels

# --- UI Setup ---
st.set_page_config(page_title="NeuroScan", page_icon="🧠", layout="wide")

st.title("🧠 NeuroScan: Brain Tumor Detection")
st.markdown("""
Upload a brain MRI scan to detect potential tumors.
The app leverages a **U-Net** deep learning model to segment and highlight tumor regions.
""")

col1, col2 = st.columns([1, 2])

with col1:
    uploaded_file = st.file_uploader("Choose an MRI Scan", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # Load image
    image = Image.open(uploaded_file).convert('L') # Convert to grayscale
    image_np = np.array(image)
    
    st.sidebar.header("Processing")
    with st.spinner("Loading Model & Analyzing..."):
        model = load_model()
        
        # Inference
        img_resized, img_clahe, pred_mask = predict_tumor(model, image_np)
        
        # Metrics
        confidence, area = calculate_metrics(pred_mask, THRESHOLD)
        
        # Overlay
        overlay = create_heatmap_overlay(img_clahe, pred_mask, THRESHOLD)
    
    # Display Results
    st.success("Analysis Complete")
    
    # Metrics Layout
    met1, met2, met3 = st.columns(3)
    met1.metric("Tumor Detected", "Yes" if area > 0 else "No")
    met2.metric("Confidence Score", f"{confidence:.2%}")
    met3.metric("Est. Tumor Area", f"{int(area)} px")
    
    # Visuals
    scale_col1, scale_col2 = st.columns(2)
    
    with scale_col1:
        st.subheader("Original Scan (CLAHE)")
        # Show the processed input (CLAHE) because that's what the model sees
        st.image(img_clahe, caption="Processed Input", use_container_width=True, clamp=True, channels='GRAY')
        
    with scale_col2:
        st.subheader("Tumor Highlight")
        st.image(overlay, caption="Prediction Overlay", use_container_width=True, clamp=True, channels='RGB')
        
    with st.expander("See Raw Prediction Mask"):
        st.image(pred_mask, caption="Probability Heatmap", use_container_width=True, clamp=True)

else:
    st.info("Please upload an image to begin.")
