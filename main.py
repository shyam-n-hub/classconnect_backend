"""
ClassConnect — Face Recognition API
FastAPI backend with DeepFace for face registration and verification.
"""

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import json
import logging
import face_service

# ─── Logging ─────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ─── App ─────────────────────────────────────────────────────────────
app = FastAPI(
    title="ClassConnect Face Recognition API",
    version="1.0.0",
    description="DeepFace-powered face registration and verification"
)

# CORS — allow React Native to connect
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def health_check():
    return {"status": "online", "service": "ClassConnect Face Recognition API"}


@app.post("/register-face")
async def register_face(image: UploadFile = File(...)):
    """
    Register a face: detect, validate, and return FaceNet embedding.

    Returns:
        - SUCCESS + embedding array
        - NO_FACE / MULTIPLE_FACES / LOW_RESOLUTION / BLURRY_IMAGE / INVALID_IMAGE
    """
    try:
        image_bytes = await image.read()

        if len(image_bytes) == 0:
            return JSONResponse(
                status_code=400,
                content={"status": "INVALID_IMAGE", "message": "Empty image file"}
            )

        logger.info(f"[register-face] Processing image ({len(image_bytes)} bytes)")
        result = face_service.extract_embedding(image_bytes)

        if result["status"] != "SUCCESS":
            status_messages = {
                "NO_FACE": "No face detected. Please capture a clear photo of your face.",
                "MULTIPLE_FACES": "Multiple faces detected. Only one person should be in the photo.",
                "LOW_RESOLUTION": "Image resolution is too low. Please use a higher quality camera.",
                "BLURRY_IMAGE": "Image is too blurry. Please hold the camera steady.",
                "INVALID_IMAGE": "Could not process this image. Please try again.",
                "PROCESSING_ERROR": "Face processing failed. Please try again.",
            }
            return JSONResponse(
                status_code=400,
                content={
                    "status": result["status"],
                    "message": status_messages.get(result["status"], "Unknown error"),
                    "embedding": None
                }
            )

        logger.info(f"[register-face] Embedding extracted ({len(result['embedding'])} dimensions)")
        return {
            "status": "SUCCESS",
            "message": "Face registered successfully",
            "embedding": result["embedding"]
        }

    except Exception as e:
        logger.error(f"[register-face] Error: {e}")
        return JSONResponse(
            status_code=500,
            content={"status": "SERVER_ERROR", "message": str(e), "embedding": None}
        )


@app.post("/verify-face")
async def verify_face(
    image: UploadFile = File(...),
    embedding: str = Form(...)
):
    """
    Verify a face against a stored embedding.

    Input: selfie image + stored embedding (JSON string)
    Output: MATCH / NOT_MATCH / NO_FACE / MULTIPLE_FACES etc.
    """
    try:
        image_bytes = await image.read()

        if len(image_bytes) == 0:
            return JSONResponse(
                status_code=400,
                content={"status": "INVALID_IMAGE", "message": "Empty image file", "match": False, "score": 0}
            )

        # Parse the stored embedding
        try:
            stored_embedding = json.loads(embedding)
        except json.JSONDecodeError:
            return JSONResponse(
                status_code=400,
                content={"status": "INVALID_EMBEDDING", "message": "Invalid embedding data", "match": False, "score": 0}
            )

        # Step 1: Extract embedding from the new selfie (with face detection)
        logger.info(f"[verify-face] Processing selfie ({len(image_bytes)} bytes)")
        extract_result = face_service.extract_embedding(image_bytes)

        if extract_result["status"] != "SUCCESS":
            status_messages = {
                "NO_FACE": "No face detected in your selfie. Please take a clear photo of your face.",
                "MULTIPLE_FACES": "Multiple faces detected. Only you should be in the frame.",
                "LOW_RESOLUTION": "Image resolution is too low. Please get closer.",
                "BLURRY_IMAGE": "Image is too blurry. Please hold the camera steady.",
                "INVALID_IMAGE": "Could not process this image. Please try again.",
                "PROCESSING_ERROR": "Face processing failed. Please try again.",
            }
            return JSONResponse(
                status_code=400,
                content={
                    "status": extract_result["status"],
                    "message": status_messages.get(extract_result["status"], "Unknown error"),
                    "match": False,
                    "score": 0
                }
            )

        # Step 2: Compare embeddings
        new_embedding = extract_result["embedding"]
        compare_result = face_service.compare_embeddings(stored_embedding, new_embedding)

        logger.info(f"[verify-face] Score: {compare_result['score']}, Status: {compare_result['status']}")

        return {
            "status": compare_result["status"],
            "match": compare_result["status"] == "MATCH",
            "score": compare_result["score"],
            "threshold": compare_result["threshold"],
            "message": (
                "Face verified successfully!"
                if compare_result["status"] == "MATCH"
                else f"Face does not match (score: {compare_result['score'] * 100:.1f}%, need ≥{compare_result['threshold'] * 100:.0f}%)"
            )
        }

    except Exception as e:
        logger.error(f"[verify-face] Error: {e}")
        return JSONResponse(
            status_code=500,
            content={"status": "SERVER_ERROR", "message": str(e), "match": False, "score": 0}
        )


if __name__ == "__main__":
    import uvicorn
    logger.info("Starting ClassConnect Face Recognition API on port 8000...")
    uvicorn.run(app, host="0.0.0.0", port=8000)
