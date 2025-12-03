import os
import json
import joblib
import numpy as np
import pandas as pd
from azureml.core.model import Model

def init():
    global model, encoders
    model_dir = os.getenv("AZUREML_MODEL_DIR")
    model_path = os.path.join(model_dir, "model/model.pkl")
    encoder_path = os.path.join(model_dir, "model/encoders.pkl")
    
    try:
        model = joblib.load(model_path)
        encoders = joblib.load(encoder_path)
    except Exception as e:
        raise

def run(raw_data):
    try:
        data = json.loads(raw_data)["data"]
        
        cols = [
            'store_id', 'city', 'zipcode', 'county', 
            'category', 'vendor', 'itemno', 
            'pack', 'bottle_volume_ml', 'cost_price', 'retail_price', 
            'year', 'month', 'is_weekend', 'qty_sold'
        ]
        
        input_df = pd.DataFrame(data, columns=cols)
        
        input_df['margin'] = input_df['retail_price'] - input_df['cost_price']
        
        categorical_cols = ['city', 'county', 'category', 'vendor', 'store_id', 'itemno', 'zipcode']
        
        for col in categorical_cols:
            if col in encoders:
                le = encoders[col]
                input_df[col] = input_df[col].astype(str).apply(lambda x: x if x in le.classes_ else le.classes_[0])
                input_df[col] = le.transform(input_df[col])
        
        result_log = model.predict(input_df)
        result_real = np.expm1(result_log)
        
        return result_real.tolist()
        
    except Exception as e:
        return {"error": str(e)}
