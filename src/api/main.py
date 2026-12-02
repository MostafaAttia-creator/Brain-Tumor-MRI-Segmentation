import io
from pathlib import Path
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from PIL import Image
from src.api.schemas import PredictionResponse
from src.inference.predictor import BrainTumorPredictor

app = FastAPI(title="Brain Tumor MRI Segmentation API", version="1.0.0")
predictor = BrainTumorPredictor("models/best.pt")
FRONTEND_PATH = Path("frontend/index.html")


@app.get("/", response_class=HTMLResponse)
async def home():
    if not FRONTEND_PATH.exists():
        raise HTTPException(status_code=404, detail="Frontend not found")
    return HTMLResponse(content=FRONTEND_PATH.read_text(encoding="utf-8"))


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...), threshold: float = 0.5):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Invalid image file")

    image_bytes = await file.read()
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Could not decode image") from exc

    return predictor.predict(image=image, threshold=threshold)