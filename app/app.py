import streamlit as st
import numpy as np
import pickle
import os
import pandas as pd
import matplotlib.pyplot as plt

# ------------------ Page Config ------------------
st.set_page_config(page_title="Crop Recommendation", layout="wide")

# ------------------ Load CSS ------------------
if os.path.exists("styles/style.css"):
    with open("styles/style.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ------------------ Load Model ------------------
model_path = "models/crop_model.pkl"
if os.path.exists(model_path):
    model = pickle.load(open(model_path, "rb"))
else:
    st.error("❌ Model file not found!")
    st.stop()

# ------------------ Home Page ------------------
st.markdown('<div class="title">🌱 Crop Recommendation System</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Smart crop selection using Machine Learning</div>',
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="card">
    <h3>🌾 About This Project</h3>
    <p>
    This system helps farmers choose the most suitable crop based on
    soil nutrients and weather conditions using a supervised machine learning model.
    </p>
    </div>
    """,
    unsafe_allow_html=True
)

# ------------------ Start Button ------------------
if "start" not in st.session_state:
    st.session_state.start = False

if st.button("🚀 Start Crop Recommendation"):
    st.session_state.start = True

# ------------------ Input Section ------------------
if st.session_state.start:

    st.markdown(
        '<div class="card"><h3>📝 Enter Soil & Climate Details</h3></div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        N = st.number_input("Nitrogen (N)", 0, 200)
        P = st.number_input("Phosphorus (P)", 0, 200)
        K = st.number_input("Potassium (K)", 0, 200)

    with col2:
        temperature = st.number_input("Temperature (°C)")
        humidity = st.number_input("Humidity (%)")

    with col3:
        ph = st.number_input("Soil pH")
        rainfall = st.number_input("Rainfall (mm)")

    # ------------------ Prediction ------------------
    if st.button("🌾 Recommend Crop"):
        input_data = np.array([[N, P, K, temperature, humidity, ph, rainfall]])

        # Model prediction
        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]
        crops = model.classes_

        # ------------------ Top 3 Crops ------------------
        prob_df = pd.DataFrame({
            "Crop": crops,
            "Probability": probabilities
        }).sort_values(by="Probability", ascending=False)

        top3_df = prob_df.head(3)

        # Display recommended crop
        st.success(f"✅ Recommended Crop: **{prediction.upper()}**")
        st.markdown("### 📊 Top 3 Crop Recommendations with Confidence Score")
        st.table(top3_df.reset_index(drop=True))

        # ------------------ Compact Chart ------------------
        # Reduced size for better display
        fig, ax = plt.subplots(figsize=(6, 3), dpi=100)
        
        # Create horizontal bar chart
        bars = ax.barh(top3_df["Crop"], top3_df["Probability"], 
                       color='#2e7d32', height=0.5, edgecolor='#1b5e20', linewidth=1.2)
        
        # Invert y-axis so highest probability is on top
        ax.invert_yaxis()
        
        # Set labels with smaller font sizes
        ax.set_xlabel("Confidence Score", fontsize=11, fontweight='bold', color='#2e7d32')
        ax.set_xlim(0, 1)
        
        # Style the ticks with smaller fonts
        ax.tick_params(axis='y', labelsize=10, colors='#424242')
        ax.tick_params(axis='x', labelsize=9, colors='#424242')
        
        # Add grid for better readability
        ax.grid(axis='x', alpha=0.3, linestyle='--', linewidth=0.5)
        ax.set_axisbelow(True)
        
        # Add probability labels on bars
        for i, v in enumerate(top3_df["Probability"]):
            ax.text(v + 0.02, i, f"{v:.2f}", 
                   color='#1b5e20', va='center', fontsize=10, fontweight='bold')
        
        # Remove top and right spines for cleaner look
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#cccccc')
        ax.spines['bottom'].set_color('#cccccc')
        
        # Adjust layout to prevent label cutoff
        plt.tight_layout()
        
        # Display chart with specific width (not using container width)
        st.pyplot(fig, use_container_width=False)
        
        # Close the figure to free memory
        plt.close(fig)