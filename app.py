# app.py
import streamlit as st
import numpy as np
import pickle
import shap
import matplotlib.pyplot as plt

# -------------------------------
# Cache model loading
# -------------------------------
@st.cache_resource
def load_model():
    with open("D:/LUMS internship/ML_deployment/student_productivity_model/final_model.sav", "rb") as f:
        model = pickle.load(f)
    return model

model = load_model()

# -------------------------------
# App UI
# -------------------------------
st.title("Student Productivity Prediction 🌿")
st.write("Fill in the student's details to predict productivity score.")

# -------------------------------
# Inputs
# -------------------------------
age = st.number_input("Age", 10, 100, 20)
study_hours_per_day = st.slider("Study Hours per Day", 0.0, 24.0, 5.0, 0.5)
sleep_hours = st.slider("Sleep Hours", 0.0, 24.0, 7.0, 0.5)
phone_usage_hours = st.slider("Phone Usage Hours", 0.0, 24.0, 3.0, 0.5)
social_media_hours = st.slider("Social Media Hours", 0.0, 24.0, 2.0, 0.5)
youtube_hours = st.slider("YouTube Hours", 0.0, 24.0, 1.0, 0.5)
gaming_hours = st.slider("Gaming Hours", 0.0, 24.0, 1.5, 0.5)

# -----------------------------
# Validation: sum of hours <= 24
# -----------------------------
total_hours = study_hours_per_day + sleep_hours + phone_usage_hours + social_media_hours + youtube_hours + gaming_hours

if total_hours > 24:
    st.error(f"❌ The total hours per day cannot exceed 24! Currently: {total_hours} hours.")
    st.stop()  # Stop execution here, disable submission

breaks_per_day = st.number_input("Breaks per Day", 0, 20, 3)
coffee_intake_mg = st.number_input("Coffee Intake (mg)", 0, 1000, 150)
exercise_minutes = st.number_input("Exercise Minutes", 0, 500, 30)
assignments_completed = st.number_input("Assignments Completed", 0, 100, 4)
attendance_percentage = st.number_input("Attendance (%)", 0.0, 100.0, 90.0)
stress_level = st.number_input("Stress Level (1–10)", 1, 10, 3)
focus_score = st.number_input("Focus Score (0–100)", 0, 100, 80)
final_grade = st.number_input("Final Grade (0–100)", 0.0, 100.0, 85.0)

gender = st.selectbox("Gender", ["Female", "Male", "Other"])
gender_Female = int(gender == "Female")
gender_Male = int(gender == "Male")
gender_Other = int(gender == "Other")

# -------------------------------
# Prediction
# -------------------------------
if st.button("Predict Productivity"):
    input_data = np.array([[
        age, study_hours_per_day, sleep_hours, phone_usage_hours,
        social_media_hours, youtube_hours, gaming_hours, breaks_per_day,
        coffee_intake_mg, exercise_minutes, assignments_completed,
        attendance_percentage, stress_level, focus_score, final_grade,
        gender_Female, gender_Male, gender_Other
    ]])

    
    prediction = model.predict(input_data)

    

    st.success(f"Predicted Productivity Score: {prediction[0]:.2f}")

    # -------------------------------
    # SHAP Explanation (safe version)
    # -------------------------------
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(input_data)

    st.subheader("Why this prediction?")
    fig, ax = plt.subplots()
    shap.bar_plot(
        shap_values[0],
        feature_names=[
            'age','study_hours','sleep_hours','phone_usage',
            'social_media','youtube','gaming','breaks',
            'coffee','exercise','assignments',
            'attendance','stress','focus','final_grade',
            'gender_Female','gender_Male','gender_Other'
        ],
        show=False
    )
    st.pyplot(fig)

    # -------------------------------
    # User-friendly SHAP explanation
    # -------------------------------
    st.subheader("Understanding the SHAP Graph 🌟")
    st.info("""
    - **Red bars = helping** → This factor is increasing productivity for this student.
    - **Blue bars = hurting** → This factor is decreasing productivity for this student.
    - Blue doesn’t mean the factor is bad in general; red doesn’t mean it’s always good.
    - Example: You studied 4 hours but the bar is blue → it’s because the average student studies more hours, so this value is pulling the score down.
    - Essentially, the graph compares this student's value to the average student to show what is pushing the score up or down.
    """)

