import pickle
from flask import Flask, request, jsonify, render_template
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

application = Flask(__name__)
app=application
## import ridge regression model and scaler
ridge_model=pickle.load(open("models/ridge_model.pkl","rb"))
standard_scaler=pickle.load(open("models/scaler.pkl","rb"))
@app.route('/')
def index():
    return render_template('index.html')
@app.route('/predict',methods=['GET','POST'])
def predict_datapoint():
    if request.method=='POST':
        Temperature=float(request.form.get['Temperature'])
        RH=float(request.form.get['RH'])
        Ws=float(request.form.get['Ws'])
        Rain=float(request.form.get['Rain'])
        FFMC=float(request.form.get['FFMC'])
        DMC=float(request.form.get['DMC'])
        DC=float(request.form.get['DC'])
        ISI=float(request.form.get['ISI'])
        Classes=float(request.form.get['Classes'])
        Region=float(request.form.get['Region'])
        new_data_predict=standard_scaler.transform([[Temperature,RH,Ws,Rain,FFMC,DMC,DC,ISI,Classes,Region]])
        result=ridge_model.predict(new_data_predict)
        return render_template('home.html',result=result[0])
    else:
        return render_template('home.html')
if __name__ == '__main__':
    application.run(host="0.0.0.0")