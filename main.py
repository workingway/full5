from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
import os
import uvicorn
import importlib.util

# Paths
MODEL_PATH = Path(__file__).parent / "model" / "detectability_model.pkl"
DATA_PATH = Path(__file__).parent / "data" / "exoplanet_detectability_scores.csv"
TRAIN_SCRIPT = Path(__file__).parent / "model" / "train_model.py"

# FastAPI app
app = FastAPI(title="Exoplanet Detectability API")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Helper functions
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model file not found. Please run training first.")
    return joblib.load(MODEL_PATH)

def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError("Data file not found. Please run training first.")
    df = pd.read_csv(DATA_PATH, low_memory=False)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan).fillna(0)
    return df

def json_safe(df: pd.DataFrame):
    for col in df.columns:
        if np.issubdtype(df[col].dtype, np.integer):
            df[col] = df[col].astype(int)
        elif np.issubdtype(df[col].dtype, np.floating):
            df[col] = df[col].apply(lambda x: float(x) if np.isfinite(x) else 0.0)
        else:
            df[col] = df[col].astype(str)
    return df

# Load model on startup
model = None
try:
    model = load_model()
except Exception as e:
    print("Warning: Model not loaded on startup:", e)

# API endpoints
@app.get("/")
def read_root():
    return {"message": "Exoplanet Detectability API is running"}

@app.get("/top_candidates")
def top_candidates(n: int = 100):
    df = load_data()
    if "detectability_score" not in df.columns:
        raise HTTPException(status_code=500, detail="detectability_score column missing")
    top = df.sort_values("detectability_score", ascending=False).head(n)
    return json_safe(top).to_dict(orient="records")

@app.get("/all_scores")
def all_scores():
    df = load_data()
    return json_safe(df).to_dict(orient="records")

@app.get("/predict_one")
def predict_one(planet: str):
    df = load_data()
    row = df[df["pl_name"].str.lower() == planet.lower()]
    if row.empty:
        raise HTTPException(status_code=404, detail="Planet not found")
    rec = row.iloc[0].to_dict()
    for k, v in rec.items():
        if isinstance(v, (np.integer, np.int64)):
            rec[k] = int(v)
        elif isinstance(v, (np.floating, np.float64)):
            rec[k] = float(v) if np.isfinite(v) else 0.0
        elif v is None:
            rec[k] = ""
        else:
            rec[k] = str(v)
    return rec

@app.post("/retrain")
def retrain():
    spec = importlib.util.spec_from_file_location("train_model", str(TRAIN_SCRIPT))
    train_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train_mod)
    try:
        train_mod.train_and_save(
            data_csv=Path(__file__).parent / "data" / "exoplanets.csv",
            out_model=MODEL_PATH,
            out_scores=DATA_PATH
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Training failed: {e}")
    global model
    model = load_model()
    return {"message": "Retrain complete"}

# Run app
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port)
