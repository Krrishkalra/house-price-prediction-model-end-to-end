from flask import Flask, request, render_template
import numpy as np
import joblib

application = Flask(__name__) 
app = application

model = joblib.load('modules/model.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    features = [
        float(request.form['MedInc']),
        float(request.form['HouseAge']),
        float(request.form['AveRooms']),
        float(request.form['AveBedrms']),
        float(request.form['Population']),
        float(request.form['AveOccup']),
        float(request.form['Latitude']),
        float(request.form['Longitude'])
    ]

    final_features = np.array([features])
    prediction = model.predict(final_features)[0]

    return render_template(
        'index.html',
        prediction_text=f"Predicted House Price: ${round(prediction * 100000, 2)}"
    )

if __name__ == "__main__":
    app.run(debug=True)