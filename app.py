from flask import Flask, render_template, request, jsonify
import numpy as np

import pandas as pd
import pickle
app = Flask(__name__)
model=pickle.load(open("LinearRegressionModel.pkl",'rb'))

# Load the CSV file
car = pd.read_csv("Cleaned_Car.csv")

@app.route('/')
def index():
    companies = sorted(car['company'].unique())
    car_models = sorted(car['name'].unique())
    year = sorted(car['year'].unique(), reverse=True)
    fuel_type = car['fuel_type'].unique()
    companies.insert(0,"select company")
    
    return render_template('index.html', 
                         companies=companies, 
                         car_models=car_models, 
                         year=year, 
                         fuel_type=fuel_type)
@app.route('/get_car_models', methods=['POST'])
def get_car_models():
    data = request.get_json()
    company_name = data['company']
    models = sorted(car[car['company'] == company_name]['name'].unique())
    return jsonify({'models': models})
@app.route('/predict',methods=['POST'])
def predict():
    company=request.form.get('company')
    car_models=request.form.get('car_models')
    year=int(request.form.get('year'))
    fuel_type=request.form.get('fuel_type')
    kms_driven=int(request.form.get('kilo_driven'))

    print(company,car_models,year,fuel_type,kms_driven)

    prediction = model.predict(pd.DataFrame([[car_models,company,year,kms_driven,fuel_type]],columns=['name','company','year','kms_driven','fuel_type']))
    print(prediction[0])

    return str(np.round(prediction[0],2))
if __name__ == "__main__":
    app.run(debug=True)
#AJAX?
#  AJAX is a technique that allows web pages to send and receive data from a server without reloading the whole page
# | Technology                     | Role                            |
# | ------------------------------ | ------------------------------- |
# | **JavaScript**                 | To send/receive the data        |
# | **XMLHttpRequest / fetch API** | To make background server calls |
# | **JSON**                       | To send/receive data format     |
# | **Flask/PHP/Node**             | Server-side that responds       |
#JSON?
# JSON stands for JavaScript Object Notation.
# It is a lightweight data format used for storing and exchanging data.

# It’s easy for humans to read and easy for machines to parse
# Key-value pairs (like Python dictionaries)

# Arrays (like Python lists)

# Values: strings, numbers, booleans, null, arrays, or other object
