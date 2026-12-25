from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .predict import MODELS_DIR, MODEL_FILES, SpamPredictor, load_metrics


app = FastAPI(title="SpamLab", version="1.0.0")
STATIC_DIR = Path(__file__).resolve().parent / "static"


class PredictionRequest(BaseModel):
	email: str = Field(min_length=1, max_length=20000)


@lru_cache(maxsize=1)
def get_predictor() -> SpamPredictor:
	return SpamPredictor()


@app.get("/api/health")
def health() -> dict[str, object]:
	required = [MODELS_DIR / filename for _, filename in MODEL_FILES.values()]
	required.append(MODELS_DIR / "tfidf_vectorizer.pkl")
	missing = [path.name for path in required if not path.is_file()]
	return {"status": "ready" if not missing else "models_missing", "missing": missing}


@app.get("/api/metrics")
def metrics() -> dict[str, object]:
	return {"models": load_metrics()}


@app.post("/api/predict")
def predict(request: PredictionRequest) -> dict[str, object]:
	email = request.email.strip()
	if not email:
		raise HTTPException(status_code=422, detail="Enter an email to analyze.")
	try:
		return get_predictor().predict(email)
	except FileNotFoundError as error:
		raise HTTPException(status_code=503, detail=str(error)) from error


@app.get("/")
def frontend() -> FileResponse:
	return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
