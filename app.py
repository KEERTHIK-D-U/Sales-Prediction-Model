from flask import Flask, render_template, request
import pickle
import numpy as np
import pandas as pd
from datetime import datetime

app = Flask(__name__)

# Load your model
model = pickle.load(open('model.pkl', 'rb'))

@app.route('/', methods=['GET'])
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # get the date input
        date_str = request.form['date']
        # convert to features your model expects
        date_obj = datetime.strptime(date_str, '%Y-%m-%d')
        # Example: maybe you extract day, month, year, etc
        day = date_obj.day
        month = date_obj.month
        year = date_obj.year

        # Construct feature array – customize as per your model’s features
        features = np.array([[day, month, year]])
        # If you need scaling, etc, apply here.

        pred = model.predict(features)[0]
        # Format the prediction value
        pred_value = round(pred, 2)

        return render_template('index.html', prediction=pred_value)
    except Exception as e:
        # for debugging
        return render_template('index.html', prediction="Error: " + str(e))

if __name__ == '__main__':
    app.run(debug=True)
