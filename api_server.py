"""
FastAPI Server for Face Recognition
Provides REST API for real-time face recognition
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn
import numpy as np
import cv2
import torch
from PIL import Image
import io
import base64
from typing import List, Dict, Optional
import json
import os

from face_verification import FaceIdentifier
from face_database import FaceDatabase
from face_detector import get_face_detector


app = FastAPI(title="Face Recognition API", version="2.0.0")

# Enable CORS for Streamlit
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for model and database
face_identifier = None
face_database = None
face_detector = None
config = {}


def load_config():
    """Load configuration from file"""
    config_path = "api_config.json"
    if os.path.exists(config_path):
        print("Loading configuration from {}".format(config_path))
        with open(config_path, 'r') as f:
            return json.load(f)
    else:
        print("Configuration file {} not found.".format(config_path))
        # Default configuration
        return {
            "model_path": None,
            "database_path": None,
            "model_type": "resnet50",
            "embedding_dim": 512,
            "threshold": 0.5,
            "confidence_threshold": 0.3,
            "top_k": 3
        }


def initialize_system():
    """Initialize face recognition system"""
    global face_identifier, face_database, face_detector, config

    config = load_config()

    # Initialize face detector (always initialize this)
    # Note: MTCNN has issues with MPS, so we force CPU for face detection
    try:
        print("Initializing face detector...")
        face_detector = get_face_detector(device='cpu', image_size=128)
        print("Face detector initialized on CPU!")
    except Exception as e:
        print(f"Error initializing face detector: {e}")
        face_detector = None

    if config.get("model_path") and config.get("database_path"):
        if os.path.exists(config["model_path"]) and os.path.exists(config["database_path"]):
            try:
                print("Loading face recognition system...")
                face_identifier = FaceIdentifier(
                    model_path=config["model_path"],
                    model_type=config["model_type"],
                    embedding_dim=config["embedding_dim"]
                )
                face_identifier.load_database(config["database_path"])

                face_database = FaceDatabase(
                    model_path=config["model_path"],
                    model_type=config["model_type"],
                    embedding_dim=config["embedding_dim"]
                )
                face_database.load(config["database_path"])

                print("System loaded successfully!")
                return True
            except Exception as e:
                print(f"Error loading system: {e}")
                return False

    print("Model or database not configured")
    return False


@app.on_event("startup")
async def startup_event():
    """Initialize on startup"""
    initialize_system()


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Face Recognition API",
        "version": "2.0.0",
        "status": "running" if face_identifier else "not initialized"
    }


@app.get("/status")
async def get_status():
    """Get system status"""
    if not face_identifier:
        return {
            "initialized": False,
            "message": "System not initialized. Configure model and database first."
        }

    stats = face_database.get_statistics()

    return {
        "initialized": True,
        "num_persons": stats.get("num_persons", 0),
        "total_images": stats.get("total_images", 0),
        "model_type": config.get("model_type"),
        "embedding_dim": config.get("embedding_dim"),
        "threshold": config.get("threshold")
    }


@app.post("/configure")
async def configure_system(
    model_path: str,
    database_path: str,
    model_type: str = "resnet50",
    embedding_dim: int = 512,
    threshold: float = 0.5
):
    """Configure the face recognition system"""
    global config

    config["model_path"] = model_path
    config["database_path"] = database_path
    config["model_type"] = model_type
    config["embedding_dim"] = embedding_dim
    config["threshold"] = threshold

    # Save config
    with open("api_config.json", 'w') as f:
        json.dump(config, f, indent=2)

    # Initialize
    success = initialize_system()

    if success:
        return {"status": "success", "message": "System configured and loaded"}
    else:
        raise HTTPException(status_code=500, detail="Failed to initialize system")


@app.post("/recognize/image")
async def recognize_from_image(file: UploadFile = File(...)):
    """
    Recognize face from uploaded image (detects and crops face first)
    Returns top-K matches
    """
    if not face_identifier:
        raise HTTPException(status_code=503, detail="System not initialized")

    if not face_detector:
        raise HTTPException(status_code=503, detail="Face detector not initialized")

    try:
        # Read image
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        # Detect and crop face
        faces, face_info = face_detector.detect_and_crop_faces(img, return_largest=True)

        if not faces:
            return {
                "recognized": False,
                "matches": [],
                "num_matches": 0,
                "message": "No face detected in image"
            }

        # Use the cropped face for recognition
        cropped_face = faces[0]

        # Identify
        matches = face_identifier.identify(
            cropped_face,
            top_k=config.get("top_k", 3),
            threshold=config.get("threshold", 0.5)
        )

        results = []
        for person_id, distance in matches:
            results.append({
                "person_id": person_id,
                "name": person_id,
                "distance": float(distance),
                "confidence": float(1 - distance)  # Convert distance to confidence
            })

        # Check if recognized (distance below threshold)
        recognized = False
        if results and results[0]["person_id"] != "unknown":
            if results[0]["distance"] < config.get("confidence_threshold", 0.3):
                recognized = True

        return {
            "recognized": recognized,
            "matches": results,
            "num_matches": len(results),
            "face_detected": True,
            "face_confidence": float(face_info[0]['confidence'])
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/recognize/frame")
async def recognize_from_frame(frame_data: Dict):
    """
    Recognize face from base64 encoded frame (detects and crops face first)
    Used for real-time camera feed
    """
    if not face_identifier:
        raise HTTPException(status_code=503, detail="System not initialized")

    if not face_detector:
        raise HTTPException(status_code=503, detail="Face detector not initialized")

    try:
        # Decode base64 image
        img_data = base64.b64decode(frame_data["image"].split(",")[1])
        nparr = np.frombuffer(img_data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        # Detect and crop face
        faces, face_info = face_detector.detect_and_crop_faces(img, return_largest=True)

        if not faces:
            return {
                "recognized": False,
                "alert_person": None,
                "matches": [],
                "timestamp": frame_data.get("timestamp"),
                "message": "No face detected in frame"
            }

        # Use the cropped face for recognition
        cropped_face = faces[0]

        # Recognize face
        matches = face_identifier.identify(
            cropped_face,
            top_k=config.get("top_k", 3),
            threshold=config.get("threshold", 0.5)
        )

        results = []
        for person_id, distance in matches:
            # Get person name from database
            person_name = person_id
            if person_id in face_database.database:
                person_name = face_database.database[person_id]["metadata"].get("name", person_id)

            results.append({
                "person_id": person_id,
                "name": person_name,
                "distance": float(distance),
                "confidence": float(1 - distance)
            })

        # Check if high-confidence match
        recognized = False
        alert_person = None

        if results and results[0]["person_id"] != "unknown":
            if results[0]["distance"] < config.get("confidence_threshold", 0.3):
                recognized = True
                alert_person = results[0]["name"]

        return {
            "recognized": recognized,
            "alert_person": alert_person,
            "matches": results,
            "timestamp": frame_data.get("timestamp"),
            "face_detected": True,
            "face_confidence": float(face_info[0]['confidence'])
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/database/persons")
async def get_all_persons():
    """Get list of all persons in database"""
    if not face_database:
        raise HTTPException(status_code=503, detail="System not initialized")

    persons = []
    for person_id, data in face_database.database.items():
        persons.append({
            "person_id": person_id,
            "name": data["metadata"].get("name", person_id),
            "num_images": data["num_images"],
            "metadata": data["metadata"]
        })

    return {"persons": persons, "total": len(persons)}


@app.post("/database/add_person")
async def add_person_to_database(
    person_id: str,
    name: str,
    files: List[UploadFile] = File(...)
):
    """Add a new person to the database (with face detection and cropping)"""
    if not face_database:
        raise HTTPException(status_code=503, detail="System not initialized")

    if not face_detector:
        raise HTTPException(status_code=503, detail="Face detector not initialized")

    try:
        # Detect and crop faces from uploaded images
        cropped_face_paths = []
        skipped_files = []

        for idx, file in enumerate(files):
            contents = await file.read()

            # Convert to PIL Image
            nparr = np.frombuffer(contents, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            # Detect and crop face
            faces, face_info = face_detector.detect_and_crop_faces(img, return_largest=True)

            if faces:
                # Save cropped face
                cropped_path = f"temp_cropped_{person_id}_{idx}_{file.filename}"
                faces[0].save(cropped_path)
                cropped_face_paths.append(cropped_path)
                print(f"✓ Face detected in {file.filename} (confidence: {face_info[0]['confidence']:.2f})")
            else:
                skipped_files.append(file.filename)
                print(f"✗ No face detected in {file.filename}, skipping...")

        if not cropped_face_paths:
            raise HTTPException(
                status_code=400,
                detail=f"No faces detected in any of the uploaded images. Please upload images with clear faces."
            )

        # Add to database with cropped faces
        face_database.add_person(
            person_id=person_id,
            image_paths=cropped_face_paths,
            metadata={"name": name}
        )

        # Save database
        face_database.save(config["database_path"])

        # Reload identifier
        face_identifier.load_database(config["database_path"])

        # Clean up temp files
        for path in cropped_face_paths:
            if os.path.exists(path):
                os.remove(path)

        response_msg = f"Added {name} to database with {len(cropped_face_paths)} face(s)"
        if skipped_files:
            response_msg += f". Skipped {len(skipped_files)} image(s) without detected faces: {', '.join(skipped_files)}"

        return {
            "status": "success",
            "message": response_msg,
            "person_id": person_id,
            "num_images": len(cropped_face_paths),
            "skipped_images": skipped_files
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/database/person/{person_id}")
async def remove_person(person_id: str):
    """Remove a person from the database"""
    if not face_database:
        raise HTTPException(status_code=503, detail="System not initialized")

    try:
        if person_id in face_database.database:
            del face_database.database[person_id]
            face_database.save(config["database_path"])
            face_identifier.load_database(config["database_path"])

            return {
                "status": "success",
                "message": f"Removed {person_id} from database"
            }
        else:
            raise HTTPException(status_code=404, detail="Person not found")

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/config")
async def get_config():
    """Get current configuration"""
    return config


if __name__ == "__main__":
    print("Starting Face Recognition API Server...")
    print("API Documentation: http://localhost:8000/docs")
    initialize_system()
    uvicorn.run(app, host="0.0.0.0", port=8000)