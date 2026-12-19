import pickle
import pytest
from fastapi.testclient import TestClient
from scr import api
from tests.test_pipeline import build_test_pipeline, make_df


@pytest.fixture
def client_with_model(tmp_path, monkeypatch):
    X = make_df(10)
    y = [150.0] * 10
    pipe = build_test_pipeline()
    pipe.fit(X, y)

    model_path = tmp_path / "model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(pipe, f)

    monkeypatch.setattr(api, "MODEL_PATH", str(model_path))
    api.load_model()
    return TestClient(api.app)


def test_predict_endpoint(client_with_model):
    payload = {
        "latitude": 51.5,
        "longitude": -0.1,
        "accommodates": 2,
        "bathrooms": 1.0,
        "bedrooms": 1.0,
        "beds": 1.0,
        "minimum_nights": 2.0,
        "neighbourhood_cleansed": "Westminster",
        "property_type": "Entire rental unit",
        "room_type": "Entire home/apt",
    }
    response = client_with_model.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
    assert isinstance(data["prediction"], float)
