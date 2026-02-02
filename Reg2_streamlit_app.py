import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib

# Load the trained model and scaler
model = tf.keras.models.load_model('../models/trained_model.h5')
scaler = joblib.load('../models/scaler.pkl')

st.title('Student Marks Prediction')

st.write('Enter the number of courses and study time to predict the student\'s marks.')

# Get user input
number_courses = st.number_input('Number of Courses', min_value=1, max_value=10, value=5)
time_study = st.number_input('Study Time (hours per day)', min_value=1.0, max_value=10.0, value=5.0)

# Make a prediction
if st.button('Predict'):
    # Create a dataframe from the user input
    input_data = pd.DataFrame({
        'number_courses': [number_courses],
        'time_study': [time_study]
    })

    # Scale the input data
    input_scaled = scaler.transform(input_data)

    # Make a prediction
    prediction = model.predict(input_scaled)

    # Display the prediction
    st.write(f'The predicted marks are: **{prediction[0][0]:.2f}**')
