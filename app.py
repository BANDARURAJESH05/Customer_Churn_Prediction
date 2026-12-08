"""

"""
from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# Load model and scaler
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    probability = None
    error = None

    if request.method == "POST":
        try:
            data = request.form

            row = {
                "gender_Male": int(data["gender"] == "Male"),
                "Partner_Yes": int(data["Partner"] == "Yes"),
                "Dependents_Yes": int(data["Dependents"] == "Yes"),
                "PhoneService_Yes": int(data["PhoneService"] == "Yes"),
                "MultipleLines_No phone service": int(data["PhoneService"] == "No"),
                "MultipleLines_Yes": int(data.get("MultipleLines") == "Yes"),
                "InternetService_Fiber optic": int(data["InternetService"] == "Fiber optic"),
                "InternetService_No": int(data["InternetService"] == "No"),
            }

            addons = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                      "TechSupport", "StreamingTV", "StreamingMovies"]

            for col in addons:
                value = "No internet service" if data["InternetService"] == "No" else data.get(col, "No")
                row[col + "_No internet service"] = int(value == "No internet service")
                row[col + "_Yes"] = int(value == "Yes")

            row.update({
                "PaperlessBilling_Yes": int(data["PaperlessBilling"] == "Yes"),
                "PaymentMethod_Credit card (automatic)": int(data["PaymentMethod"] == "Credit card (automatic)"),
                "PaymentMethod_Electronic check": int(data["PaymentMethod"] == "Electronic check"),
                "PaymentMethod_Mailed check": int(data["PaymentMethod"] == "Mailed check"),
                "Contract_res": {"Month-to-month": 0, "One year": 1, "Two year": 2}[data["Contract"]],
                "SeniorCitizen": int(data["SeniorCitizen"] == "Yes"),
                "tenure": float(data["tenure"]),
                "MonthlyCharges": float(data["MonthlyCharges"]),
                "TotalCharges_replaced": float(data["TotalCharges"]) if data.get("TotalCharges", "").strip()
                                         else float(data["tenure"]) * float(data["MonthlyCharges"])
            })

            df = pd.DataFrame([row])
            df = df[scaler.feature_names_in_]

            scaled_data = scaler.transform(df)

            result = model.predict(scaled_data)[0]
            probability = round(model.predict_proba(scaled_data)[0][1] * 100, 1)

            prediction = "Likely to leave" if result == 1 else "Likely to stay"

        except Exception as e:
            error = str(e)

    return render_template(
        "index.html",
        prediction=prediction,
        probability=probability,
        error=error,
        saved=request.form.to_dict()
    )


if __name__ == "__main__":
    app.run(debug=True)
