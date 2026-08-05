from flask import Flask,jsonify,request,render_template
from  sklearn.preprocessing import StandardScaler
import numpy as np
import pandas as pd
import pickle

practice=Flask(__name__)
app=practice

scaled=StandardScaler(open('scaler.pkl','rb'))
model=pickle.load(open('ridge.pkl','rb'))

@app.route("/home")
def welcome():
    return "hello crazy nischal is here"

@app.route("/landing")
def index():
    return render_template(index.html)

@app.route("/predictd",methods=['GET','POST'])
def predict():
    if request.method=="POST":
        pass
    else:
        


if __name__=="__main__":
    practice.run(debug=True,host=0.0.0.0)

