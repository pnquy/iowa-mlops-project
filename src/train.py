import argparse
import pandas as pd
import numpy as np
import joblib
import os
import mlflow
import mlflow.sklearn
import gc
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error, r2_score

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, help="Input data path")
    args = parser.parse_args()

    mlflow.start_run()

    print("[FULL DATA MODE - 100%] Starting Training (Safe Type Casting)...")
    
    cols_to_use = [
        'store_id', 'city', 'zipcode', 'county',        
        'category', 'vendor', 'itemno',                 
        'pack', 'bottle_volume_ml', 'cost_price', 'retail_price', 
        'year', 'month', 'is_weekend', 'revenue', 'qty_sold' 
    ]
    
    # SỬA LỖI: Đọc tất cả là float32 trước để tránh lỗi NaN
    dtype_optimization = {
        'pack': 'float32',
        'bottle_volume_ml': 'float32',
        'cost_price': 'float32',
        'retail_price': 'float32',
        'year': 'float32',
        'month': 'float32',
        'is_weekend': 'float32',
        'revenue': 'float32',
        'qty_sold': 'float32'
    }

    df = pd.read_csv(args.data, usecols=cols_to_use, dtype=dtype_optimization, low_memory=False)
    print(f"Loaded Raw Data: {len(df):,} rows.")

    # Xóa dữ liệu lỗi/trống
    df.dropna(inplace=True)

    # Ép kiểu lại về Int cho các cột số nguyên (để tiết kiệm RAM)
    int_cols = ['pack', 'year', 'month', 'is_weekend', 'qty_sold']
    for col in int_cols:
        df[col] = df[col].astype('int32')

    print(f"Cleaned Data: {len(df):,} rows.")
    
    df['margin'] = df['retail_price'] - df['cost_price']
    
    df = df[df['revenue'] > 0]
    df['log_revenue'] = np.log1p(df['revenue'])

    df['store_id'] = df['store_id'].astype(str)
    df['itemno'] = df['itemno'].astype(str)
    df['zipcode'] = df['zipcode'].astype(str)

    categorical_cols = ['city', 'county', 'category', 'vendor', 'store_id', 'itemno', 'zipcode']
    encoders = {}

    for col in categorical_cols:
        le = LabelEncoder()
        top_values = df[col].value_counts().nlargest(50).index
        df[col] = df[col].apply(lambda x: x if x in top_values else 'Other')
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le
    
    os.makedirs('outputs', exist_ok=True)
    joblib.dump(encoders, 'outputs/encoders.pkl')

    drop_cols = ['revenue', 'log_revenue'] 
    X = df.drop(columns=drop_cols)
    y = df['log_revenue']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    del df
    gc.collect()
    print("RAM cleaned. Training started...")

    print(f"Training with {X.shape[1]} features...")
    model = RandomForestRegressor(n_estimators=50, max_depth=15, n_jobs=-1, random_state=42)
    model.fit(X_train, y_train)

    preds_log = model.predict(X_test)
    preds_real = np.expm1(preds_log)
    y_test_real = np.expm1(y_test)
    
    rmse = mean_squared_error(y_test_real, preds_real, squared=False)
    r2 = r2_score(y_test_real, preds_real)
    
    print(f"RMSE: {rmse:.2f}")
    print(f"R2: {r2:.4f}") 

    mlflow.log_metric("RMSE", rmse)
    mlflow.log_metric("R2_Score", r2)

    mlflow.sklearn.log_model(model, artifact_path="model", registered_model_name="iowa-sales-forecast")
    mlflow.log_artifact("outputs/encoders.pkl", artifact_path="model")

    mlflow.end_run()

if __name__ == "__main__":
    main()
