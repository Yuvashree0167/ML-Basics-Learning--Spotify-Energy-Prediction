import logging
from fastapi import FastAPI, HTTPException
from pathlib import Path
from prediction import EnergyPredictor, SongRequest

# 1. Logging setup
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    force=True,
)
logger = logging.getLogger(__name__)

# 2. Create FastAPI application
app = FastAPI(
    title="Spotify Energy Prediction API",
    description="API to predict the energy of a Spotify song",
    version="1.0"
)

# 3. Load the prediction model
MODEL_PATH = Path(__file__).resolve().parent / "random_forest_model.pkl"
predictor = EnergyPredictor(MODEL_PATH)
logger.info("API ready")


# 4. Home endpoint
@app.get("/")
def home():
    logger.info("Home endpoint called")
    return {"message": "Spotify Energy Prediction API is running"}


# 5. Prediction endpoint
@app.post("/predict")
def predict_energy(request: SongRequest):
    # Convert validated input into a dictionary
    song = request.model_dump()
    logger.info(f"Prediction request received: {song}")

    try:
        prediction = predictor.predict(song)
    except Exception as error:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {error}")

    result = round(prediction, 3)
    logger.info(f"Predicted energy: {result}")

    # Return input and prediction as JSON
    return {
        "input": song,
        "predicted_energy": result
    }

# 4. Prediction endpoint
@app.post("/predict")
def predict_energy(request: SongRequest):
    # Convert validated input into a dictionary
    song = request.model_dump()

    try:
        prediction = predictor.predict(song)
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {error}")

    result = round(prediction, 3)

    # Show input and output in the terminal
    print("Input:", song)
    print("Predicted energy:", result)

    # Return input and prediction as JSON
    return {
        "input": song,
        "predicted_energy": result
    }