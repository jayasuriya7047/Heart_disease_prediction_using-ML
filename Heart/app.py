from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np

app = Flask(__name__)

# Load the trained model and scaler
model = joblib.load("xgboost_heart_model.pkl")
scaler = joblib.load("scaler.pkl")

@app.route('/')
def homepage():
    return render_template('homepage.html')

@app.route('/heart')
def heart():
    return render_template('heart.html')

@app.route("/heart1", methods=["POST"])
def heart1():
    try:
        # List of features for the model
        features = [
            "age", "sex", "cp", "trestbps", "chol", "fbs", 
            "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"
        ]
        
        # Collect form data
        data = []
        for feature in features:
            value = request.form.get(feature)
            if value is None or value == '':
                raise ValueError(f"Missing value for {feature}")  # Raise error if any field is missing
            try:
                data.append(float(value))  # Try to convert to float
            except ValueError:
                raise ValueError(f"Invalid value for {feature}. Expected a number.")
        
        # Convert input data to a numpy array and normalize it
        data = np.array(data).reshape(1, -1)
        data_scaled = scaler.transform(data)

        # Make the prediction
        prediction = model.predict(data_scaled)
        
        # Determine the result (Positive or Negative)
        result = "Positive" if prediction[0] == 1 else "Negative"
        
        # Log the result to debug
        print(f"Prediction result: {result}")

        # Render the result page
        return render_template('heartshow.html', prediction1=prediction[0])

    except Exception as e:
        print(f"Error: {str(e)}")
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)
