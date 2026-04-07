import pandas as pd
import joblib

# Load model (correct way)
model = joblib.load("models/predict_invoice_flag_model.pkl")

def predict_invoice_flag(input_data):
    df = pd.DataFrame(input_data)
    prediction = model.predict(df)
    return {"Predicted_Flag": prediction}