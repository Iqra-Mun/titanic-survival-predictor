import streamlit as st
import joblib
import numpy as np

model = joblib.load('titanic_model.pkl')

st.title('Titanic Survival Predictor')
st.write('Apna data dalo aur dekho — survive karte ya nahi?')

pclass = st.selectbox('Ticket Class', [1, 2, 3])
sex = st.radio('Gender', ['Male', 'Female'])
sex_num = 0 if sex == 'Male' else 1
age = st.slider('Age', 1, 80, 25)
fare = st.number_input('Fare', min_value=0.0, max_value=500.0, value=32.0)

if st.button('Predict'):
    input_data = np.array([[pclass, sex_num, age, fare]])
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]
    if prediction == 1:
        st.success(f'SURVIVED! Chance: {probability*100:.1f}%')
    else:
        st.error(f'Did Not Survive. Chance: {probability*100:.1f}%')
