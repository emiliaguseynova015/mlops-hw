import io
import pandas as pd
from unittest.mock import MagicMock


def prepare_data(df):
    lower = df["price"].quantile(0.05)
    upper = df["price"].quantile(0.95)
    df_clean = df[(df["price"] >= lower) & (df["price"] <= upper)].copy()
    X = df_clean.drop(columns=["price", "listing_id", "snapshot_date"])
    y = df_clean["price"]
    return X, y


def test_data_preparation():
    sample = pd.DataFrame({
        "listing_id": range(10),
        "snapshot_date": ["2026-03-21"] * 10,
        "latitude": [51.5] * 10,
        "longitude": [-0.1] * 10,
        "accommodates": [2] * 10,
        "bathrooms": [1.0] * 10,
        "bedrooms": [1.0] * 10,
        "beds": [1.0] * 10,
        "minimum_nights": [1.0] * 10,
        "neighbourhood_cleansed": ["Westminster"] * 10,
        "property_type": ["Entire rental unit"] * 10,
        "room_type": ["Entire home/apt"] * 10,
        "price": [100, 110, 120, 130, 140, 150, 160, 170, 180, 190],
    })
    X, y = prepare_data(sample)
    assert "price" not in X.columns
    assert len(X) == len(y)
    assert y.dtype in ("float64", "int64")


def test_read_s3_mock():
    mock_s3 = MagicMock()
    mock_s3.get_object.return_value = {
        "Body": io.BytesIO(b"a,b\n1,2\n3,4\n")
    }
    obj = mock_s3.get_object(Bucket="test-bucket", Key="test.csv")
    df = pd.read_csv(obj["Body"])
    assert list(df.columns) == ["a", "b"]
    assert len(df) == 2
