Heart Disease Prediction using Machine Learning

This project is a Heart Disease Prediction System built using Python, Machine Learning, and Streamlit. The system allows users to input health parameters and predicts the likelihood of heart disease. It also provides downloadable prescriptions and visual insights."# heart_disease_prediction" 

Overview:
Heart disease is one of the leading causes of death worldwide. This project predicts the risk of heart disease using patient health data. By leveraging machine learning models, it helps in early detection and preventive care.

Features:
1.Predicts Heart Disease Risk based on user input
2.Multiple ML Models: Logistic Regression, Random Forest, Gradient Boosting
3.User-friendly Interface built with Streamlit
4.Downloadable PDF Prescription/Report
5.Simulated IoT Integration for real-time data inputs
6.Provides health insights and preventive recommendations

Dataset:
Source: Kaggle Heart Disease Dataset
Features include: Age, Sex, Chest Pain Type, Blood Pressure, Cholesterol, Fasting Blood Sugar, ECG Results, Max Heart Rate, Exercise Induced Angina, ST Depression, Slope of ST segment, Number of major vessels, Thalassemia
Target variable: Heart Disease Presence (0 = No, 1 = Yes)

Technologies Used:
1.Python 3.12
2.Machine Learning Libraries: scikit-learn, XGBoost
3.Deep Learning: TensorFlow/Keras (if used)
4.Web App Framework: Streamlit

Installation:
1.Clone the repository:
      git clone <YOUR_GITHUB_REPO_URL>
      cd heart-disease-prediction
2.Create a virtual environment:
      python -m venv venv
3.Activate the environment:
Windows:
       venv\Scripts\activate
4.Linux/Mac:
       source venv/bin/activate

Install dependencies:
      pip install -r requirements.txt

Usage:
Run the app:
      python -m streamlit run app.py


Enter patient data in the input form
Click Predict to get the risk assessment
Download the PDF prescription/report if required
Model Details

Models trained:
Logistic Regression – simple, interpretable
Random Forest – handles non-linear relationships well
Gradient Boosting – high accuracy.

The model is trained on the dataset using standard preprocessing and validated using test data.

Future Enhancements:
Deploy on Cloud (Heroku/AWS).
Integrate Real-time IoT devices for patient monitoring.
Add Explainable AI for model decisions.
Multi-language support for wider accessibility.
Data Visualization: Matplotlib, Seaborn

PDF Generation: ReportLab
