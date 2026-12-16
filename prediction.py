import pickle
import pandas as pd
from pathlib import Path
from pydantic import BaseModel
# 1. Define the input data model
class SongRequest(BaseModel):
    loudness: float
    acousticness: float
    danceability: float
    speechiness: float
    instrumentalness: float
    liveness: float
    valence: float
    tempo: float
    duration_ms: float

    key: int
    mode: int
    time_signature: int
    genre: str
# 2. Define feature order
FEATURE_ORDER = [
    "loudness",
    "acousticness",
    "danceability",
    "speechiness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
    "duration_ms",
    "key",
    "mode",
    "time_signature",
    "genre"
]
# 3. Create class-based prediction model
class EnergyPredictor:

    def __init__(self, model_path):

        # Load the trained ML model
        model_path = Path(model_path)

        with open(model_path, "rb") as f:
            self.model = pickle.load(f)
    # 4. Prediction method
    def predict(self, song):
        # Validate input
        request = SongRequest(**song)
        # Convert input into DataFrame
        frame = pd.DataFrame(
            [request.model_dump()]
        )[FEATURE_ORDER]
        # Make prediction
        prediction = self.model.predict(frame)
        return float(prediction[0])
