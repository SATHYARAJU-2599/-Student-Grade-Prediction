import streamlit as st
import pandas as pd
import joblib

# Load model & encoder
model = joblib.load("student_model.pkl")
le = joblib.load("label_encoder.pkl")

# Page config
st.set_page_config(page_title="Student Grade Predictor", page_icon="🎓", layout="centered")

# Custom CSS with animated gradient
st.markdown("""
    <style>
        body {
            margin: 0;
            height: 100vh;
            background: linear-gradient(270deg, #6dd5ed, #2193b0, #9b59b6, #f39c12);
            background-size: 800% 800%;
            animation: gradientMove 15s ease infinite;
        }

        @keyframes gradientMove {
            0% { background-position: 0% 50%; }
            50% { background-position: 100% 50%; }
            100% { background-position: 0% 50%; }
        }

        .main {
            background-color: rgba(255, 255, 255, 0.9);
            border-radius: 15px;
            padding: 25px;
            box-shadow: 0 6px 18px rgba(0,0,0,0.2);
        }
        h1 {
            color: #2C3E50;
            text-align: center;
            font-size: 40px !important;
        }
        .stButton>button {
            background: linear-gradient(45deg, #3498db, #9b59b6);
            color: white;
            font-weight: bold;
            border-radius: 12px;
            padding: 10px 25px;
            border: none;
            font-size: 18px;
        }
        .stButton>button:hover {
            background: linear-gradient(45deg, #9b59b6, #3498db);
            transform: scale(1.05);
        }
        .result-box {
            padding: 20px;
            border-radius: 12px;
            text-align: center;
            font-size: 26px;
            font-weight: bold;
            margin-top: 20px;
        }
        .grade-A {background-color: #d4efdf; color: #1d8348; border: 3px solid #27ae60;}
        .grade-B {background-color: #fcf3cf; color: #b7950b; border: 3px solid #f1c40f;}
        .grade-C {background-color: #fdebd0; color: #ca6f1e; border: 3px solid #e67e22;}
        .grade-D, .grade-F {background-color: #f5b7b1; color: #922b21; border: 3px solid #e74c3c;}
    </style>
""", unsafe_allow_html=True)

# Title
st.markdown("<h1>🎓 Student Grade Prediction Dashboard</h1>", unsafe_allow_html=True)

# Input section
st.markdown("### ✍️ Enter Student Details")

col1, col2 = st.columns(2)
with col1:
    attendance = st.number_input("📌 Attendance (%)", min_value=0, max_value=100, value=75)
    assignments = st.number_input("📝 Assignments Score", min_value=0, max_value=100, value=70)
with col2:
    test_score = st.number_input("🧪 Test Score", min_value=0, max_value=100, value=65)
    extra = st.selectbox("🎭 Extra Activities", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")

# Prediction
if st.button("🔮 Predict Grade"):
    input_data = pd.DataFrame([[attendance, assignments, test_score, extra]],
                              columns=["Attendance", "Assignments", "TestScore", "ExtraActivities"])
    prediction = model.predict(input_data)
    grade = le.inverse_transform(prediction)[0]

    grade_class = f"grade-{grade}"
    st.markdown(f"<div class='result-box {grade_class}'>📊 Predicted Grade: {grade}</div>", unsafe_allow_html=True)

# Dataset preview
st.markdown("### 📂 Student Dataset Preview")
df = pd.read_csv("dataset.csv")
st.dataframe(df, use_container_width=True)

# Charts
st.markdown("### 📈 Student Performance Overview")
st.bar_chart(df[["Attendance", "Assignments", "TestScore"]])
