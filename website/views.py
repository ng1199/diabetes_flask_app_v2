from flask import Blueprint, render_template, request
import numpy as np
import pickle
import os

views = Blueprint("views", __name__)

# Load model once
model_path = os.path.join("model", "logistic_regression_model.sav")
with open(model_path, "rb") as f:
    model = pickle.load(f)

@views.route("/", methods=["GET", "POST"])
def home():
    result = None
    if request.method == "POST":
        try:
            input_data = [
                int(request.form["HighBP"]),
                int(request.form["HighChol"]),
                float(request.form["BMI"]),
                int(request.form["Smoker"]),
                int(request.form["PhysActivity"]),
                int(request.form["HeartDiseaseorAttack"]),
                int(request.form["GenHlth"]),
                int(request.form["Age"])
            ]

            prediction = model.predict([input_data])[0]
            if prediction == 0:
                result = "Low Risk"
            elif prediction == 1:
                result = "Medium Risk"
            else:
                result = "High Risk"
        except:
            result = "Error: Invalid input"
    return render_template("index.html", result=result)
