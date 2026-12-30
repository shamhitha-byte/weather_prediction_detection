
import os
import joblib
import pandas as pd

from flask import Flask, render_template, request

# Project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", ".."))

app = Flask(
    __name__,
    template_folder=os.path.join(PROJECT_DIR, "frontend", "templates"),
    static_folder=os.path.join(PROJECT_DIR, "frontend", "static")
)

# Load trained models
linear_model = joblib.load(
    os.path.join(BASE_DIR, "linear_regression_model .pkl")
)

logistic_model = joblib.load(
    os.path.join(BASE_DIR, "logistic_regression_model.pkl")
)


# Home page
@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")


# Weather prediction
@app.route("/predict", methods=["POST"])
def predict():
    try:
        tavg = float(request.form["tavg"])
        tmin = float(request.form["tmin"])
        tmax = float(request.form["tmax"])
        prcp = float(request.form["prcp"])

        if not (tmin <= tavg <= tmax and prcp >= 0):
            return render_template(
                "index.html",
                error="Please enter valid weather values."
            )

        data = pd.DataFrame({
            "tavg": [tavg],
            "tmin": [tmin],
            "tmax": [tmax],
            "prcp": [prcp]
        })

        temperature = linear_model.predict(data)[0]

        rain = logistic_model.predict(data)[0]

        probability = logistic_model.predict_proba(data)[0][1]

        rain_result = (
            "Rain Expected" if rain == 1
            else "No Significant Rain Expected"
        )

        return render_template(
            "index.html",
            temperature=round(float(temperature), 2),
            rain_result=rain_result,
            probability=round(float(probability) * 100, 2)
        )

    except ValueError:
        return render_template(
            "index.html",
            error="Please enter numbers only."
        )


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
