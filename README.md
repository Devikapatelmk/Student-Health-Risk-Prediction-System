# 🎓 Student Health Risk Prediction System

## 📌 Project Overview

The **Student Health Risk Prediction System** is a Machine Learning-based web application developed to predict a student's mental health risk level. The system classifies students into one of three categories:

- 🟢 Low Risk
- 🟠 Medium Risk
- 🔴 High Risk

The prediction is based on academic performance, attendance, behavioral factors, stress level, anxiety, depression, sleep hours, and social interaction.

The project is built using **Python**, **Scikit-learn**, and **Streamlit**.

---

# 🚀 Features

- Predicts student health risk instantly
- Three risk categories: Low, Medium, and High
- Displays prediction probability for each category
- Provides health suggestions based on prediction
- Interactive and user-friendly Streamlit interface
- Machine Learning model with high prediction accuracy

---

# 🛠️ Technologies Used

- Python 3.x
- Google Colab
- Visual Studio Code
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib

---

# 📂 Dataset

The dataset contains **1000 student records** with **10 attributes**.

### Input Features

- Academic Score
- Attendance
- Activity Hours
- Behavior Issues
- Stress Score
- Anxiety Score
- Depression Score
- Sleep Hours
- Social Interaction

### Target Variable

- Risk Category
  - Low
  - Medium
  - High

Dataset Source:
Kaggle – Student Mental Health Risk Dataset

---

# 🤖 Machine Learning Models Used

The following machine learning algorithms were trained and compared:

- Logistic Regression
- Decision Tree
- Random Forest
- K-Nearest Neighbors (KNN)

After evaluation, **Logistic Regression** was selected as the final model because it achieved the highest performance.

---

# 📊 Model Performance

| Model | Accuracy |
|--------|---------:|
| Logistic Regression | **95.5%** |
| Random Forest | 86.5% |
| KNN | 80.5% |
| Decision Tree | 77.5% |

Cross Validation Accuracy:

**94.7%**

---

# 📈 Important Features

Feature importance analysis showed that the most influential factors are:

1. Depression Score
2. Stress Score
3. Anxiety Score
4. Social Interaction
5. Behavior Issues
6. Sleep Hours
7. Academic Score
8. Attendance
9. Activity Hours

---

# 🖥️ Streamlit Application

The application allows users to:

- Enter student information
- Predict health risk
- View prediction probabilities
- Receive health recommendations

---

# 📁 Project Structure

```
Student_Health_Risk_Project/
│
├── app.py
├── student_health_model.pkl
├── scaler.pkl
├── mental_health_risk_dataset.csv
├── requirements.txt
├── README.md
└── screenshots/
```

---

# ▶️ How to Run the Project

## Step 1

Clone the repository

```bash
git clone https://github.com/yourusername/Student_Health_Risk_Prediction.git
```

## Step 2

Move into the project folder

```bash
cd Student_Health_Risk_Prediction
```

## Step 3

Install the required libraries

```bash
pip install -r requirements.txt
```

## Step 4

Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your web browser.

---

# 📋 Sample Prediction

Example Input:

- Academic Score: 85
- Attendance: 95
- Stress Score: 2
- Anxiety Score: 2
- Depression Score: 1
- Sleep Hours: 8

Prediction:

🟢 Low Risk

---

# 📌 Project Workflow

1. Data Collection
2. Data Exploration
3. Data Preprocessing
4. Feature Scaling
5. Model Training
6. Model Evaluation
7. Model Validation
8. Feature Importance Analysis
9. Streamlit Deployment
10. Final Testing

---

# 📚 Future Enhancements

- Integration with real-time student databases
- AI-powered personalized health recommendations
- Email alerts for high-risk students
- Dashboard for educational institutions
- Cloud deployment
