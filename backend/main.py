from io import BytesIO
import logging

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

from .inference import get_model_catalog, get_runtime_status, predict_image, validate_chest_xray_image


logger = logging.getLogger(__name__)

app = FastAPI(
    title="Chest X-Ray Disease Detection API",
    description="FastAPI backend for the diploma thesis chest X-ray classifier demo.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {
        "name": "Chest X-Ray Disease Detection API",
        "health": "/api/health",
        "models": "/api/models",
        "prediction": "/api/predict",
    }


@app.get("/api/health")
def health():
    return get_runtime_status()


@app.get("/api/models")
def models():
    return {"models": get_model_catalog()}


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image file.")

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")

    try:
        image = Image.open(BytesIO(contents)).convert("RGB")
    except UnidentifiedImageError as exc:
        raise HTTPException(status_code=400, detail="The uploaded file could not be read as an image.") from exc

    try:
        validation = validate_chest_xray_image(image)
        if not validation.accepted:
            raise HTTPException(status_code=422, detail=validation.to_payload())

        return predict_image(image, filename=file.filename or "uploaded-image", validation=validation)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Prediction failed for uploaded file: %s", file.filename)
        raise HTTPException(
            status_code=500,
            detail={
                "title": "Analysis failed",
                "message": f"Backend prediction error: {exc}",
                "stage": "prediction",
            },
        ) from exc
