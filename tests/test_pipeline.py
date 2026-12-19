import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer


def build_test_pipeline():
    num_features = ["latitude", "longitude", "accommodates", "bathrooms", "bedrooms", "beds", "minimum_nights"]
    cat_features = ["neighbourhood_cleansed", "property_type", "room_type"]

    num_t = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_t = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    pre = ColumnTransformer([
        ("num", num_t, num_features),
        ("cat", cat_t, cat_features),
    ])
    return Pipeline([
        ("preprocessor", pre),
        ("regressor", RandomForestRegressor(n_estimators=10, max_depth=3, random_state=42)),
    ])


def make_df(n=20):
    return pd.DataFrame({
        "latitude": np.random.uniform(51.4, 51.6, n),
        "longitude": np.random.uniform(-0.2, 0.1, n),
        "accommodates": np.random.randint(1, 5, n),
        "bathrooms": np.random.choice([1.0, 2.0], n),
        "bedrooms": np.random.choice([1.0, 2.0], n),
        "beds": np.random.choice([1.0, 2.0], n),
        "minimum_nights": np.random.choice([1.0, 2.0, 5.0], n),
        "neighbourhood_cleansed": np.random.choice(["Westminster", "Wandsworth"], n),
        "property_type": np.random.choice(["Entire rental unit", "Entire condo"], n),
        "room_type": np.random.choice(["Entire home/apt", "Private room"], n),
    })


def test_pipeline_predictions_count():
    X = make_df(20)
    y = np.random.uniform(50, 300, 20)
    pipe = build_test_pipeline()
    pipe.fit(X, y)
    preds = pipe.predict(X)
    assert len(preds) == len(X)
    assert preds.ndim == 1
