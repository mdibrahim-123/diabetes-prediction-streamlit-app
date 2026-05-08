
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression

st.title("Model Deployment: Logistic Regression")

st.sidebar.header("USER INPUTS")

def user_input_features():
    Pregnancies = st.sidebar.number_input("Pregnancies", min_value=0, step=1, format="%d")
    Glucose = st.sidebar.number_input("Glucose", min_value=0, step=1, format="%d")
    BloodPressure = st.sidebar.number_input("Blood Pressure", min_value=0, step=1, format="%d")
    SkinThickness = st.sidebar.number_input("Skin Thickness", min_value=0, step=1, format="%d")
    Insulin = st.sidebar.number_input("Insulin", min_value=0, step=1, format="%d")
    BMI = st.sidebar.number_input("Boday Mass Index")
    DiabetesPedigreeFunction = st.sidebar.number_input("DiabetesPedigreeFunction")
    Age = st.sidebar.number_input("Age", min_value=0, step=1, format="%d")
    data = {"Pregnancies" : Pregnancies, 
            "Glucose" : Glucose,
            "BloodPressure" : BloodPressure,
            "SkinThickness" : SkinThickness,
            "Insulin": Insulin,
            "BMI" : BMI,
            "DiabetesPedigreeFunction" : DiabetesPedigreeFunction,
            "Age" : Age}
    features_X = pd.DataFrame(data, index=[0]) 
    return features_X

df = user_input_features()

st.subheader("User Input Parameters")
st.write(df)

import pickle

scaler = pickle.load(open("scaler.pkl", "rb"))
model = pickle.load(open("model.pkl", "rb"))

df_scaled = scaler.transform(df)
prediction = model.predict(df_scaled)

st.subheader("Predicted Result")

if prediction[0] == 1:
    st.write("The person is Diabetic")
else:
    st.write("The person is Non-Diabetic")

