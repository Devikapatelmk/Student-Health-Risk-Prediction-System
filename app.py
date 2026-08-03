import joblib
import pandas as pd
import streamlit as st


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Student Health Risk Prediction",
    page_icon="🧠",
    layout="centered",
    initial_sidebar_state="collapsed"
)


# =========================================================
# LOAD TRAINED MODEL AND SCALER
# =========================================================

@st.cache_resource
def load_files():
    model = joblib.load("student_health_model.pkl")
    scaler = joblib.load("scaler.pkl")
    return model, scaler


try:
    model, scaler = load_files()

except FileNotFoundError:
    st.error(
        "❌ Model files were not found. Make sure "
        "`student_health_model.pkl` and `scaler.pkl` "
        "are present in the same folder as `app.py`."
    )
    st.stop()

except Exception as error:
    st.error(f"❌ Error while loading the model: {error}")
    st.stop()


# =========================================================
# APPLICATION HEADER
# =========================================================

st.title("🩺 Student Health Risk Prediction System")

st.write(
    "Enter the student's academic, behavioural and mental-wellness "
    "details to predict the health-risk category."
)

st.info(
    "ℹ️ This application is developed for educational and "
    "health-awareness purposes only. It does not provide a "
    "medical diagnosis."
)

st.divider()


# =========================================================
# STUDENT INPUT FORM
# =========================================================

st.subheader("📋 Enter Student Details")

with st.form("student_health_form"):

    col1, col2 = st.columns(2)

    with col1:

        academic_score = st.number_input(
            "📚 Academic Score",
            min_value=0.0,
            max_value=100.0,
            value=75.0,
            step=0.1,
            help="Enter the student's academic score between 0 and 100."
        )

        activity_hours = st.number_input(
            "🏃 Activity Hours",
            min_value=0.0,
            max_value=10.0,
            value=2.0,
            step=0.1,
            help="Enter the approximate daily physical-activity hours."
        )

        stress_score = st.slider(
            "😟 Stress Score",
            min_value=1,
            max_value=10,
            value=5,
            help="1 means very low stress and 10 means very high stress."
        )

        depression_score = st.slider(
            "🌧️ Depression Score",
            min_value=1,
            max_value=10,
            value=5,
            help="1 means very low and 10 means very high."
        )

        social_interaction = st.slider(
            "🤝 Social Interaction",
            min_value=1,
            max_value=10,
            value=5,
            help="1 means very low interaction and 10 means very high."
        )

    with col2:

        attendance = st.number_input(
            "🗓️ Attendance (%)",
            min_value=0.0,
            max_value=100.0,
            value=90.0,
            step=0.1,
            help="Enter the student's attendance percentage."
        )

        behavior_issues = st.number_input(
            "⚠️ Behaviour Issues",
            min_value=0,
            max_value=3,
            value=0,
            step=1,
            help="Enter a value between 0 and 3."
        )

        anxiety_score = st.slider(
            "😰 Anxiety Score",
            min_value=1,
            max_value=10,
            value=5,
            help="1 means very low anxiety and 10 means very high anxiety."
        )

        sleep_hours = st.number_input(
            "😴 Sleep Hours",
            min_value=0.0,
            max_value=12.0,
            value=7.0,
            step=0.1,
            help="Enter the student's average sleep duration per day."
        )

    submitted = st.form_submit_button(
        "🔍 Predict Health Risk",
        use_container_width=True
    )


# =========================================================
# PREDICTION
# =========================================================

if submitted:

    student_data = pd.DataFrame({
        "Academic_Score": [academic_score],
        "Attendance": [attendance],
        "Activity_Hours": [activity_hours],
        "Behavior_Issues": [behavior_issues],
        "Stress_Score": [stress_score],
        "Anxiety_Score": [anxiety_score],
        "Depression_Score": [depression_score],
        "Sleep_Hours": [sleep_hours],
        "Social_Interaction": [social_interaction]
    })

    try:
        # Apply the same scaling used during training
        student_data_scaled = scaler.transform(student_data)

        # Generate prediction and probabilities
        prediction = model.predict(student_data_scaled)[0]
        probabilities = model.predict_proba(student_data_scaled)[0]

        risk_labels = {
            0: "Low",
            1: "Medium",
            2: "High"
        }

        predicted_risk = risk_labels.get(
            int(prediction),
            "Unknown"
        )

        st.divider()
        st.subheader("🎯 Prediction Result")

        if predicted_risk == "Low":
            st.success(
                "🟢 Predicted Health Risk: LOW"
            )

        elif predicted_risk == "Medium":
            st.warning(
                "🟠 Predicted Health Risk: MEDIUM"
            )

        elif predicted_risk == "High":
            st.error(
                "🔴 Predicted Health Risk: HIGH"
            )

        else:
            st.error("The model returned an unknown prediction.")


        # =================================================
        # PREDICTION PROBABILITIES
        # =================================================

        st.subheader("📊 Prediction Probabilities")

        probability_df = pd.DataFrame({
            "Risk Category": [
                "🟢 Low",
                "🟠 Medium",
                "🔴 High"
            ],
            "Probability (%)": [
                probabilities[0] * 100,
                probabilities[1] * 100,
                probabilities[2] * 100
            ]
        })

        probability_df["Probability (%)"] = (
            probability_df["Probability (%)"].round(2)
        )

        st.dataframe(
            probability_df,
            hide_index=True,
            use_container_width=True
        )

        chart_data = probability_df.copy()
        chart_data["Risk Category"] = [
            "Low",
            "Medium",
            "High"
        ]

        st.bar_chart(
            chart_data.set_index("Risk Category")[
                "Probability (%)"
            ]
        )


        # =================================================
        # PERSONALIZED SUGGESTIONS
        # =================================================

        st.subheader("💡 General Health Suggestions")

        suggestions = []

        if sleep_hours < 7:
            suggestions.append(
                "😴 Try to maintain approximately 7–9 hours "
                "of regular sleep each night."
            )

        if stress_score >= 7:
            suggestions.append(
                "🧘 Practise stress-management activities such "
                "as relaxation, short breaks, exercise or meditation."
            )

        if anxiety_score >= 7:
            suggestions.append(
                "💬 Consider speaking with a trusted person, "
                "counsellor or qualified healthcare professional "
                "if anxiety continues."
            )

        if depression_score >= 7:
            suggestions.append(
                "🤝 Persistent low mood should be discussed with "
                "a qualified counsellor or healthcare professional."
            )

        if activity_hours < 1:
            suggestions.append(
                "🏃 Include regular physical activity in the "
                "daily routine."
            )

        if social_interaction <= 3:
            suggestions.append(
                "👥 Maintain healthy social contact with friends, "
                "family members or supportive groups."
            )

        if attendance < 75:
            suggestions.append(
                "📅 Try to improve regular attendance and seek "
                "academic support when necessary."
            )

        if academic_score < 50:
            suggestions.append(
                "📚 Consider using a structured study plan and "
                "requesting guidance from teachers or mentors."
            )

        if behavior_issues >= 2:
            suggestions.append(
                "🌱 Consider discussing behavioural difficulties "
                "with a mentor, counsellor or trusted adult."
            )

        if suggestions:
            for suggestion in suggestions:
                st.write(f"• {suggestion}")

        else:
            st.success(
                "✅ The entered details indicate generally positive "
                "habits. Continue maintaining a balanced routine."
            )


        # =================================================
        # RISK-SPECIFIC MESSAGE
        # =================================================

        st.subheader("📌 Risk Summary")

        if predicted_risk == "Low":
            st.write(
                "The current information indicates a relatively "
                "low health-risk level. Continue maintaining healthy "
                "sleep, activity and social habits."
            )

        elif predicted_risk == "Medium":
            st.write(
                "The current information indicates a moderate "
                "health-risk level. Some habits or emotional factors "
                "may need attention."
            )

        elif predicted_risk == "High":
            st.write(
                "The current information indicates a high health-risk "
                "level. This result is not a diagnosis, but persistent "
                "concerns should be discussed with a qualified "
                "professional."
            )

    except Exception as error:
        st.error(
            f"❌ An error occurred while generating the prediction: "
            f"{error}"
        )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "⚠️ Disclaimer: This result is generated by a machine-learning "
    "model and must not be treated as medical advice, diagnosis or "
    "treatment."
)

st.caption(
    "🧠 Student Health Risk Prediction System | "
    "Developed using Python, Scikit-learn and Streamlit"
)