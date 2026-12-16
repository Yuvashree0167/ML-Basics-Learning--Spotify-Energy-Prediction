import logging
import pickle
import pandas as pd
from pathlib import Path
from pydantic import BaseModel

logger = logging.getLogger(__name__)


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


# 2. Define feature order (same columns the model was trained on)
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


# 3. Class-based prediction model
class EnergyPredictor:

    def __init__(self, model_path):
        model_path = Path(model_path)
        logger.info(f"Loading model from {model_path.name}")

        try:
            with open(model_path, "rb") as f:
                self.model = pickle.load(f)
            logger.info("Model loaded successfully")
        except FileNotFoundError:
            logger.error(f"Model file not found: {model_path}")
            raise
        except (pickle.UnpicklingError, EOFError):
            logger.exception(f"Model file is corrupted: {model_path}")
            raise

    # 4. Prediction method
    def predict(self, song):
        # Validate input
        request = SongRequest(**song)

        # Convert input into a one-row DataFrame in the correct column order
        frame = pd.DataFrame([request.model_dump()])[FEATURE_ORDER]

        # Make prediction
        prediction = self.model.predict(frame)
        result = float(prediction[0])
        logger.info(f"Prediction made: {result:.3f}")
        return result


# 5. Test the model directly: python prediction.py
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    sample_song = {
        "loudness": -5.2,
        "acousticness": 0.03,
        "danceability": 0.72,
        "speechiness": 0.08,
        "instrumentalness": 0.0,
        "liveness": 0.12,
        "valence": 0.45,
        "tempo": 140.0,
        "duration_ms": 210000,
        "key": 5,
        "mode": 1,
        "time_signature": 4,
        "genre": "Dark Trap"
    }

    predictor = EnergyPredictor(
        Path(__file__).resolve().parent / "random_forest_model.pkl")
    result = predictor.predict(sample_song)

    logger.info(f"Input: {sample_song}")
    logger.info(f"Predicted energy: {round(result, 3)}")