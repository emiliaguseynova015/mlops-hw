import os
import boto3
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np


def main():
    print("--- Начало работы train.py ---")

    s3 = boto3.client(
        "s3",
        endpoint_url=os.getenv("S3_ENDPOINT", "https://storage.yandexcloud.net"),
        aws_access_key_id=os.getenv("S3_ACCESS_KEY"),
        aws_secret_access_key=os.getenv("S3_SECRET_KEY"),
        region_name="ru-central1",
    )

    bucket = os.getenv("S3_BUCKET")
    key = os.getenv("S3_KEY")

    print(f"Чтение данных из S3: {bucket}/{key}")
    obj = s3.get_object(Bucket=bucket, Key=key)
    df = pd.read_csv(obj["Body"])
    print(f"Данные загружены. Размер: {df.shape}")

    lower_bound = df['price'].quantile(0.05)
    upper_bound = df['price'].quantile(0.95)
    df_clean = df[(df['price'] >= lower_bound) & (df['price'] <= upper_bound)]

    num_features = ['latitude', 'longitude', 'accommodates', 'bathrooms', 'bedrooms', 'beds', 'minimum_nights']
    cat_features = ['neighbourhood_cleansed', 'property_type', 'room_type']

    num_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    cat_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', num_transformer, num_features),
            ('cat', cat_transformer, cat_features)
        ]
    )

    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(n_estimators=200, max_depth=15, min_samples_leaf=5, random_state=42))
    ])

    X = df_clean.drop(columns=['price', 'listing_id', 'snapshot_date'])
    y = df_clean['price']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("Обучение модели...")
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    print(f"Метрики: RMSE = {rmse:.2f}, R2 = {r2:.4f}")

    os.makedirs("/app/models", exist_ok=True)
    model_path = "/app/models/model.pkl"
    with open(model_path, 'wb') as f:
        pickle.dump(pipeline, f)
    print(f"Модель успешно сохранена в {model_path}")
    print("--- Завершение train.py ---")


if __name__ == "__main__":
    main()
