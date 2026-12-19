import pickle
import tempfile
import os
from tests.test_pipeline import build_test_pipeline, make_df


def test_pickle_save_and_load():
    X = make_df(15)
    y = [100.0] * 15
    pipe = build_test_pipeline()
    pipe.fit(X, y)

    preds_before = pipe.predict(X)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "model.pkl")
        with open(path, "wb") as f:
            pickle.dump(pipe, f)
        with open(path, "rb") as f:
            loaded = pickle.load(f)

    preds_after = loaded.predict(X)
    assert (preds_before == preds_after).all()
