import os
import time
import pandas as pd
import joblib
import seaborn as sns
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from flask import Flask, render_template, request
import logging

app = Flask(__name__)

# Logging Setup
if not os.path.exists("logs"):
    os.mkdir("logs")

logging.basicConfig(
    filename="logs/predictions.log",
    level=logging.INFO,
    format="%(asctime)s - %(message)s"
)

# Load model
model, feature_names = joblib.load("models/model_clf.pkl")

# Load historical dataset
df = pd.read_csv("data/historical_data.csv")  # Update path if needed

# folder for charts generated
CHART_FOLDER = os.path.join("static", "charts")

# Feature ranges allowed
feature_ranges = { "RPM": (0,6000),
                   "Temperature": (0,210),
                   "Fuel_Efficiency": (0,100),
                   "Vibration_X": (0,1),
                   "Vibration_Y": (0,1),
                   "Vibration_Z": (0,1),
                   "Torque": (0,1000),
                   "Power_Output": (0,2000)
                   }


# Historical data visualization charts and graphs

def create_scatterplot_chart():
    # plt.figure(figsize=(8,5))
    sns.scatterplot(data=df, x="RPM", y="Temperature", hue="Fault_Condition")
    plt.title("Temperature Vs RPM")
    plt.xlabel("RPM")
    plt.ylabel("Temperature (C)")

    path = os.path.join(CHART_FOLDER, "scatterplot.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()


def create_vibration_histograms():
    sns.set_style("whitegrid")

    axes = ["Vibration_X", "Vibration_Y", "Vibration_Z"]

    for axis in axes:
        plt.figure(figsize=(8, 5))

        sns.histplot(
            data=df,
            x=axis,
            hue="Fault_Condition",
            bins=30,
            kde=True,
        )

        plt.title(f"{axis} Distribution by Fault Condition")
        plt.xlabel(axis)
        plt.ylabel("Density")


        path = os.path.join(CHART_FOLDER, f"{axis.lower()}_hist.png")
        plt.savefig(path, bbox_inches="tight")
        plt.close()

def create_heatmap():
    numeric_df = df.select_dtypes(include=['number'])
    corr = numeric_df.corr()

    plt.figure(figsize=(8,6))
    sns.heatmap(corr, annot=True, cmap="coolwarm")
    plt.title("Feature Correlation Heatmap")

    path = os.path.join(CHART_FOLDER, "heatmap.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()

def create_risk_bar(probability):
    fig, ax = plt.subplots(figsize=(6,1))


    ax.barh(0, 10, left=0, color='green')
    ax.barh(0, 25, left=10, color='cyan')
    ax.barh(0, 30, left=35, color='yellow')
    ax.barh(0, 35, left=65, color='red')

    ax.axvline(probability, linewidth=3)

    ax.set_xlim(0, 100)
    ax.set_yticks([])
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Failure Probability (%)")

    ax.text(probability, 0.15, f"{probability}%",
            ha='center', fontweight='bold')

    path = os.path.join(CHART_FOLDER, "meter.png")
    plt.savefig(path, bbox_inches="tight", transparent=True)
    plt.close()

#Flask Routes
@app.route("/")
def home():
    create_scatterplot_chart()
    create_vibration_histograms()
    create_heatmap()

    timestamp = int(time.time())

    return render_template(
        "index.html",
        features=feature_names,
        feature_ranges=feature_ranges,
        timestamp=timestamp
    )


@app.route("/predict", methods=["POST"])
def predict():

    input_values = []
    for f in feature_names:
        try:
            value = float(request.form.get(f))
        except (TypeError, ValueError):
            return f"Invalid input for {f}. Must be a number.", 400


        min_val, max_val = feature_ranges.get(f, (None, None))
        if min_val is not None and max_val is not None:
            if value < min_val or value > max_val:
                return f"Invalid input for {f}. Must be between {min_val} and {max_val}.", 400

        input_values.append(value)

    input_df = pd.DataFrame([input_values], columns=feature_names)

    #Generate prediction
    prediction = int(model.predict(input_df)[0])
    raw_prob = model.predict_proba(input_df)[0][prediction]

    # Map prediction to probability range
    prob_map = { 0: (0,10), 1: (10,35), 2: (35,65), 3: (65,100)}
    low, high = prob_map[prediction]
    probability = low+ (high-low)* raw_prob

    # Remaining Useful Life estimate
    rul = int(500 * (1 - probability / 100))

    # Generate risk meter chart
    create_risk_bar(probability)

    # Map prediction to status/message
    status_map = {0: "Normal Operation", 1: "Low Risk", 2: "Medium Risk", 3: "High Risk"}
    message_map = {0: "No immediate action required.", 1: "Monitor equipment regularly.", 2: "Schedule maintenance soon.", 3: "Immediate maintenance required!"}
    status = status_map.get(prediction, "Unknown Status")
    message = message_map.get(prediction, "Unknown Message")

    # Log prediction and inputs
    logging.info(
        f"Prediction made: Status={status}, Probability={int(probability)}, RUL={rul}, "
        f"Inputs={input_values}, IP={request.remote_addr}"
    )
    logging.info(f"Model Performance Check: Predicted = {prediction}")

    timestamp = int(time.time())
    return render_template(
        "result.html",
        status=status,
        message=message,
        probability=int(probability),
        rul=rul,
        timestamp=timestamp
    )

# Run Flask App
if __name__ == "__main__":
    app.run(debug=False)