import streamlit as st
import pickle
import numpy as np
import time

# ==========================================
# 1. Page Configuration & Custom Styling
# ==========================================
st.set_page_config(
    page_title="EduPredict Pro | Student Success",
    page_icon="🎓",
    layout='centered'
)

# Custom CSS for Premium Look
st.markdown("""
    <style>
    .main {
        background-color: #f5f7f9;
    }
    .stButton>button {
        width: 100%;
        border-radius: 10px;
        height: 3em;
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
        border: none;
        transition: 0.3s;
    }
    .stButton>button:hover {
        background-color: #45a049;
        border: none;
    }
    .result-card {
        padding: 20px;
        border-radius: 15px;
        background-color: white;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
    }
    </style>
    """, unsafe_allow_html=True)

# ==========================================
# 2. Load Resources (Optimized with Cache)
# ==========================================
@st.cache_resource
def load_assets():
    try:
        model = pickle.load(open('model.pkl', 'rb'))
        scaler = pickle.load(open('preprocessor.pkl', 'rb'))
        return model, scaler
    except Exception as e:
        st.error(f"Error loading files: {e}")
        return None, None

model, scaler = load_assets()

# ==========================================
# 3. Sidebar - Information
# ==========================================
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3135/3135810.png", width=100)
    st.title("About Project")
    st.info("This model leverages key academic and lifestyle factors, such as study hours, sleep duration, and mental health ratings, to predict potential exam performance.")
    st.divider()
    st.markdown("### Developer Notes")
    st.caption("Developed with ❤️ using Python & Scikit-Learn")

# ==========================================
# 4. Main UI Logic
# ==========================================
st.title("🎓 Student Performance Analytics")
st.markdown("---")

# Input Section in a nice Container
with st.container():
    st.subheader("📊 Enter Academic & Lifestyle Metrics")
    
    col1, col2 = st.columns(2, gap="large")

    with col1:
        study_hours = st.number_input("📚 Study Hours / Day", 0.0, 24.0, 5.0, step=0.5)
        attendance = st.slider("🏫 Attendance (%)", 0, 100, 85)
        sleep = st.number_input("😴 Sleep Duration (Hrs)", 0.0, 12.0, 7.0)

    with col2:
        mental_health = st.select_slider("🧠 Mental Health Rating", options=list(range(1, 11)), value=5)
        social_media = st.number_input("📱 Social Media Usage (Hrs)", 0.0, 12.0, 2.0)

# Prediction Logic
st.write(" ") # Space
if st.button('✨ Generate Prediction'):
    if model and scaler:
        with st.spinner('Analyzing patterns... Please wait.'):
            time.sleep(1) # Chota sa delay for "Human" feel
            
            # Prepare Input
            input_data = np.array([[study_hours, attendance, sleep, mental_health, social_media]])
            input_scaled = scaler.transform(input_data)
            
            # Predict
            prediction = model.predict(input_scaled)[0]
            
            # Clip score between 0-100
            final_score = max(0, min(100, round(prediction, 2)))

            # Display Result
            st.markdown("---")
            st.subheader("🎯 Prediction Result")
            
            # Metric Card Look
            st.markdown(f"""
                <div class="result-card">
                    <p style='font-size: 20px; color: #666;'>Estimated Exam Score</p>
                    <h1 style='color: #2E86C1; font-size: 60px;'>{final_score}%</h1>
                </div>
            """, unsafe_allow_html=True)

            # Feedback System
            if final_score < 50:
                st.warning("⚠️ **Alert:** Based on your current habits, you might need more focus on studies.")
            elif 50 <= final_score < 80:
                st.info("👍 **Good Work:** You are on the right track, keep improving!")
            else:
                st.balloons()
                st.success("🌟 **Excellent:** Outstanding performance predicted! Keep it up.")
    else:
        st.error("Model or Scaler files not found. Please run training script first.")

# Footer
st.markdown("---")
st.caption("Note: Predictions are based on historical data patterns and are for informational purposes only.")