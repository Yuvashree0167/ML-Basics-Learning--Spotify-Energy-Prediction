from fastapi import FastAPI
from pathlib import Path
from prediction import EnergyPredictor, SongRequest
# 1. Create FastAPI application
app = FastAPI(
    title="Spotify Energy Prediction API",
    description="API to predict the energy of a Spotify song",
    version="1.0"
)
# 2. Load the prediction modelc
MODEL_PATH = Path(__file__).resolve().parent / "random_forest_model.pkl"
predictor = EnergyPredictor(MODEL_PATH)
# 3. Home endpoint
@app.get("/")
def home():
    return {
        "message": "Spotify Energy Prediction API is running"
    }

# 4. Prediction endpoint
@app.post("/predict")
def predict_energy(request: SongRequest):
    # Convert validated input into dictionary
    song = request.model_dump()
    # Call the prediction class
    prediction = predictor.predict(song)
    # Return prediction as JSON
    return {
        "predicted_energy": prediction
    }

