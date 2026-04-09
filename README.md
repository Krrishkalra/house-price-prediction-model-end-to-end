# House Price Prediction (End-to-End ML Project)

This project is an end-to-end Machine Learning application that predicts house prices based on various features such as income, location, population, and housing characteristics. The model is built using **Random Forest Regressor**, which effectively captures non-linear relationships in real estate data.

## Features

* Data preprocessing and exploratory data analysis (EDA)
* Feature engineering and correlation analysis
* Model training using Random Forest
* Model evaluation using R² Score and RMSE
* Feature importance visualization
* Deployment using Flask web framework
* User-friendly web interface for predictions

## Tech Stack

* Python (Pandas, NumPy, Scikit-learn)
* Matplotlib & Seaborn (EDA & Visualization)
* Flask (Backend API)
* HTML/CSS (Frontend)
* Joblib (Model Serialization)

## 📊 How It Works

1. User inputs housing details through the web interface
2. Flask backend processes the input
3. Trained ML model predicts the house price
4. Result is displayed instantly on the webpage

## Note

The trained model file is not included in the repository due to GitHub file size limitations. You can generate it by running the training script.

## Run Locally

```bash
pip install -r requirements.txt
python main.py
python application.py
```

If you found this project useful, consider giving it a star!
