import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, render_template, jsonify

# Initialize the Flask app
app = Flask(__name__)

# Load all artifacts
try:
    artifacts = joblib.load('obesity_model.pkl')
    model = artifacts['model']
    le_loc = artifacts['le_loc']
    le_strat = artifacts['le_strat']
    scaler = artifacts['scaler']
    class_names = artifacts['class_names']
    print("Model and artifacts loaded successfully.")
except Exception as e:
    print(f"Error loading artifacts: {e}")
    model = None

# Main route to serve the dashboard
@app.route('/')
def home():
    return render_template('index.html')

# Prediction API route
@app.route('/predict', methods=['POST'])
def predict():
    if not model:
        return jsonify({'error': 'Model is not loaded.'}), 500

    try:
        data = request.json
        print(f"Received data: {data}")

        # --- Smart Demographic Selection ---
        # Your model was trained on ONE 'StratificationID1' (e.g., 'GENM' or 'AGE1824').
        # Your form has 4 demo fields. We must intelligently pick the MOST specific one
        # to feed to the model, defaulting to 'OVERALL'.
        
        strat_id = 'OVERALL' # Default
        if data.get('race') and data['race'] != 'OVERALL':
            strat_id = data['race']
        elif data.get('income') and data['income'] != 'OVERALL':
            strat_id = data['income']
        elif data.get('age') and data['age'] != 'OVERALL':
            strat_id = data['age']
        elif data.get('gender') and data['gender'] != 'OVERALL':
            strat_id = data['gender']
        
        print(f"Selected StratificationID for model: {strat_id}")

        # --- Preprocessing ---
        # 1. Encode text inputs
        loc_encoded = le_loc.transform([data['location']])[0]
        strat_encoded = le_strat.transform([strat_id])[0]
        
        # 2. Create feature DataFrame in the correct order
        feature_df = pd.DataFrame(
            [[float(data['year']), loc_encoded, strat_encoded]], 
            columns=['YearStart', 'LocationDesc', 'StratificationID1']
        )

        # 3. Scale the features
        scaled_features = scaler.transform(feature_df)
        
        # --- Prediction ---
        prediction_idx = model.predict(scaled_features)[0]
        prediction_name = class_names[prediction_idx]
        
        print(f"Prediction: {prediction_name}")

        # Return the prediction as JSON
        return jsonify({'prediction': prediction_name})

    except Exception as e:
        print(f"Error during prediction: {e}")
        # Send a specific error message to the frontend
        if 'Found input variables with inconsistent numbers' in str(e):
             return jsonify({'error': 'Model input feature mismatch. Check scaler.'}), 500
        elif 'ValueError' in str(e):
             return jsonify({'error': f'Invalid input value. Check spelling or data. Details: {e}'}), 400
        return jsonify({'error': f'An error occurred: {e}'}), 500

# Run the app
if __name__ == '__main__':
    app.run(debug=True)