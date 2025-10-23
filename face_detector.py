"""
Face Detection and Cropping Utility
Uses MTCNN for face detection and cropping
"""

import cv2
import numpy as np
from PIL import Image
from facenet_pytorch import MTCNN
import torch
from typing import List, Tuple, Optional, Union


class FaceDetector:
    """Face detector using MTCNN"""

    def __init__(self, device='cpu', image_size=128, margin=20, min_face_size=20):
        """
        Initialize face detector

        Args:
            device: 'cpu', 'cuda', or 'mps'
            image_size: Target size for cropped faces
            margin: Margin around detected face
            min_face_size: Minimum face size to detect
        """
        self.device = device
        self.image_size = image_size
        self.margin = margin

        # Initialize MTCNN
        self.mtcnn = MTCNN(
            image_size=image_size,
            margin=margin,
            min_face_size=min_face_size,
            thresholds=[0.6, 0.7, 0.7],  # Detection thresholds
            factor=0.709,
            post_process=True,
            device=device,
            keep_all=True  # Detect all faces
        )

        print(f"Face detector initialized on device: {device}")

    def detect_and_crop_faces(self, image: Union[np.ndarray, Image.Image],
                              return_largest: bool = True) -> Tuple[List[Image.Image], List[dict]]:
        """
        Detect and crop faces from image

        Args:
            image: Input image (numpy array or PIL Image)
            return_largest: If True, return only the largest face

        Returns:
            faces: List of cropped face images (PIL Image)
            face_info: List of dictionaries with detection info (boxes, confidence)
        """
        # Convert to PIL Image if numpy array
        if isinstance(image, np.ndarray):
            if image.shape[2] == 3:  # BGR to RGB
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(image)

        # Detect faces
        try:
            boxes, probs = self.mtcnn.detect(image)

            if boxes is None or len(boxes) == 0:
                print("No faces detected in image")
                return [], []

            # Get cropped faces
            faces = []
            face_info = []

            for i, (box, prob) in enumerate(zip(boxes, probs)):
                if prob < 0.9:  # Confidence threshold
                    continue

                # Crop face
                x1, y1, x2, y2 = [int(b) for b in box]

                # Add margin
                width = x2 - x1
                height = y2 - y1
                x1 = max(0, x1 - int(width * 0.1))
                y1 = max(0, y1 - int(height * 0.15))  # More margin at top
                x2 = min(image.width, x2 + int(width * 0.1))
                y2 = min(image.height, y2 + int(height * 0.1))

                # Crop and resize
                face = image.crop((x1, y1, x2, y2))
                face = face.resize((self.image_size, self.image_size), Image.LANCZOS)

                faces.append(face)
                face_info.append({
                    'box': [x1, y1, x2, y2],
                    'confidence': float(prob),
                    'area': (x2 - x1) * (y2 - y1)
                })

            if not faces:
                print("No faces passed confidence threshold")
                return [], []

            # Return only largest face if requested
            if return_largest and len(faces) > 1:
                largest_idx = max(range(len(faces)),
                                key=lambda i: face_info[i]['area'])
                faces = [faces[largest_idx]]
                face_info = [face_info[largest_idx]]

            print(f"Detected and cropped {len(faces)} face(s)")
            return faces, face_info

        except Exception as e:
            print(f"Error detecting faces: {e}")
            return [], []

    def detect_faces_in_frame(self, frame: np.ndarray) -> Tuple[List[np.ndarray], List[dict]]:
        """
        Detect faces in video frame (for live camera)

        Args:
            frame: Video frame (BGR numpy array)

        Returns:
            cropped_faces: List of cropped face arrays
            face_info: List of detection info
        """
        faces, face_info = self.detect_and_crop_faces(frame, return_largest=True)

        # Convert PIL Images back to numpy arrays
        cropped_faces = []
        for face in faces:
            face_array = np.array(face)
            cropped_faces.append(face_array)

        return cropped_faces, face_info

    def save_cropped_face(self, image: Union[np.ndarray, Image.Image],
                         output_path: str, return_largest: bool = True) -> bool:
        """
        Detect face and save cropped version

        Args:
            image: Input image
            output_path: Path to save cropped face
            return_largest: Only save the largest face

        Returns:
            success: True if face was detected and saved
        """
        faces, face_info = self.detect_and_crop_faces(image, return_largest=return_largest)

        if not faces:
            return False

        # Save the first (or largest) face
        faces[0].save(output_path)
        print(f"Saved cropped face to {output_path}")
        return True

    def draw_face_boxes(self, image: Union[np.ndarray, Image.Image]) -> np.ndarray:
        """
        Draw bounding boxes on detected faces

        Args:
            image: Input image

        Returns:
            annotated_image: Image with face boxes drawn
        """
        # Convert to PIL if needed
        if isinstance(image, np.ndarray):
            if len(image.shape) == 3 and image.shape[2] == 3:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(image)
        else:
            pil_image = image

        # Detect faces
        boxes, probs = self.mtcnn.detect(pil_image)

        # Convert back to numpy for drawing
        img_array = np.array(pil_image)

        if boxes is not None:
            for box, prob in zip(boxes, probs):
                if prob < 0.9:
                    continue

                x1, y1, x2, y2 = [int(b) for b in box]

                # Draw box
                cv2.rectangle(img_array, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # Draw confidence
                text = f"{prob:.2f}"
                cv2.putText(img_array, text, (x1, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        return img_array


def get_face_detector(device='cpu', image_size=128) -> FaceDetector:
    """
    Factory function to create face detector with appropriate device

    Args:
        device: Device to use ('cpu', 'cuda', 'mps', or 'auto')
        image_size: Target size for cropped faces

    Returns:
        FaceDetector instance
    """
    if device == 'auto':
        if torch.cuda.is_available():
            device = 'cuda'
        elif torch.backends.mps.is_available():
            device = 'mps'
        else:
            device = 'cpu'

    return FaceDetector(device=device, image_size=image_size)


# Example usage
if __name__ == "__main__":
    # Test face detector
    detector = get_face_detector(device='auto')

    # Test with an image
    test_image_path = "test_image.jpg"
    if os.path.exists(test_image_path):
        image = Image.open(test_image_path)
        faces, info = detector.detect_and_crop_faces(image)

        print(f"Detected {len(faces)} face(s)")
        for i, (face, face_info) in enumerate(zip(faces, info)):
            face.save(f"cropped_face_{i}.jpg")
            print(f"Face {i}: confidence={face_info['confidence']:.3f}")