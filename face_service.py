"""
Face Recognition Service — DeepFace + OpenCV
Strict face detection, single-face validation, and FaceNet embedding extraction.
"""

import cv2
import numpy as np
from deepface import DeepFace
from PIL import Image
import io
import logging

logger = logging.getLogger(__name__)

# ─── Configuration ───────────────────────────────────────────────────
FACE_MODEL = "Facenet"              # High-accuracy model
DETECTOR_BACKEND = "opencv"         # Fast, reliable detector
MATCH_THRESHOLD = 0.80              # 80% similarity required
MIN_IMAGE_SIZE = 100                # Minimum dimension in px
MAX_IMAGE_SIZE = 1024               # Resize larger images
BLUR_THRESHOLD = 50.0               # Laplacian variance threshold


def validate_image(image_bytes: bytes) -> tuple[np.ndarray, str | None]:
    """
    Validate raw image bytes:
      - Decode to OpenCV BGR
      - Check minimum resolution
      - Check blur (Laplacian variance)
      - Resize if too large
    Returns (img_array, error_message_or_None)
    """
    try:
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    except Exception:
        return None, "INVALID_IMAGE"

    if img is None:
        return None, "INVALID_IMAGE"

    h, w = img.shape[:2]

    # Check minimum resolution
    if h < MIN_IMAGE_SIZE or w < MIN_IMAGE_SIZE:
        return None, "LOW_RESOLUTION"

    # Check blur using Laplacian variance
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    if laplacian_var < BLUR_THRESHOLD:
        return None, "BLURRY_IMAGE"

    # Resize if too large (preserving aspect ratio)
    if max(h, w) > MAX_IMAGE_SIZE:
        scale = MAX_IMAGE_SIZE / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    return img, None


def detect_faces(img: np.ndarray) -> tuple[list, str | None]:
    """
    Detect faces in the image using OpenCV's Haar cascade.
    Returns (face_list, error_message_or_None)
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(80, 80)
    )

    if len(faces) == 0:
        return [], "NO_FACE"

    if len(faces) > 1:
        return faces, "MULTIPLE_FACES"

    return faces, None


def extract_embedding(image_bytes: bytes) -> dict:
    """
    Full pipeline: validate → detect face → extract FaceNet embedding
    Returns dict with either 'embedding' or 'error'
    """
    # Step 1: Validate image
    img, error = validate_image(image_bytes)
    if error:
        return {"status": error, "embedding": None}

    # Step 2: Detect faces (strict)
    faces, face_error = detect_faces(img)
    if face_error:
        return {"status": face_error, "embedding": None}

    # Step 3: Extract embedding using DeepFace
    try:
        # Convert BGR → RGB for DeepFace
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # DeepFace expects a file path, numpy array, or PIL image
        result = DeepFace.represent(
            img_path=img_rgb,
            model_name=FACE_MODEL,
            detector_backend=DETECTOR_BACKEND,
            enforce_detection=True
        )

        if not result or len(result) == 0:
            return {"status": "NO_FACE", "embedding": None}

        embedding = result[0]["embedding"]

        # L2 normalize
        emb_array = np.array(embedding, dtype=np.float64)
        norm = np.linalg.norm(emb_array)
        if norm > 0:
            emb_array = emb_array / norm

        return {
            "status": "SUCCESS",
            "embedding": emb_array.tolist()
        }

    except ValueError as e:
        error_msg = str(e).lower()
        if "face" in error_msg and "detect" in error_msg:
            return {"status": "NO_FACE", "embedding": None}
        logger.error(f"DeepFace error: {e}")
        return {"status": "PROCESSING_ERROR", "embedding": None}
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        return {"status": "PROCESSING_ERROR", "embedding": None}


def compare_embeddings(embedding1: list, embedding2: list) -> dict:
    """
    Compare two FaceNet embeddings using cosine similarity.
    Returns match status and score.
    """
    try:
        emb1 = np.array(embedding1, dtype=np.float64)
        emb2 = np.array(embedding2, dtype=np.float64)

        # L2 normalize both
        norm1 = np.linalg.norm(emb1)
        norm2 = np.linalg.norm(emb2)
        if norm1 > 0:
            emb1 = emb1 / norm1
        if norm2 > 0:
            emb2 = emb2 / norm2

        # Cosine similarity
        similarity = float(np.dot(emb1, emb2))
        similarity = max(0.0, min(1.0, similarity))

        if similarity >= MATCH_THRESHOLD:
            status = "MATCH"
        else:
            status = "NOT_MATCH"

        return {
            "status": status,
            "score": round(similarity, 4),
            "threshold": MATCH_THRESHOLD,
        }

    except Exception as e:
        logger.error(f"Comparison error: {e}")
        return {
            "status": "PROCESSING_ERROR",
            "score": 0.0,
            "threshold": MATCH_THRESHOLD,
        }
