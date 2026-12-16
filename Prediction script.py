
import pickle
import pandas as pd

from pydantic import Field, create_model


# 1. Define numerical features
NUM_FEATURES = {
    "loudness": float,
    "acousticness": float,
    "danceability": float,
    "speechiness": float,
    "instrumentalness": float,
    "liveness": float,
    "valence": float,
    "tempo": float,
    "duration_ms": float,
}

# 2. Define categorical features
CAT_FEATURES = {
    "key": int,
    "mode": int,
    "time_signature": int,
    "genre": str,
}

FEATURE_ORDER = list(NUM_FEATURES) + list(CAT_FEATURES)


# 3. Create Pydantic request model
fields = {
    name: (dtype, Field(...))
    for name, dtype in {
        **NUM_FEATURES,
        **CAT_FEATURES
    }.items()
}

SongRequest = create_model("SongRequest", **fields)


# 4. Create class-based prediction model
class EnergyPredictor:

    def __init__(self, model_path):

        # Load the trained ML pipeline
        with open(model_path, "rb") as f:
            self.model = pickle.load(f)

    def predict(self, song):

        # Validate song features
        request = SongRequest(**song)

        # Convert input into DataFrame
        frame = pd.DataFrame(
            [request.model_dump()]
        )[FEATURE_ORDER]

        # Make prediction
        prediction = self.model.predict(frame)

        return float(prediction[0])

