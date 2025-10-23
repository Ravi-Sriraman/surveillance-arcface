"""
Face Verification and Identification System
1:1 verification and 1:N identification with unknown detection
"""

import os
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
import pickle

from embedding_model import create_embedding_model
from face_dataset import get_data_transforms


class FaceVerifier:
    """
    Face Verification System (1:1 matching)
    Determines if two face images belong to the same person
    """

    def __init__(self, model_path, model_type='resnet50', embedding_dim=512,
                 device=None, threshold=None):
        """
        Args:
            model_path: Path to trained embedding model
            model_type: Type of model architecture
            embedding_dim: Dimension of embeddings
            device: Device to use
            threshold: Distance threshold for verification (if None, will be calibrated)
        """
        if device is None:
            self.device = torch.device(torch.accelerator.current_accelerator() if torch.accelerator.is_available() else 'cpu')
        else:
            self.device = device

        # Load model
        self.model = create_embedding_model(model_type, embedding_dim, pretrained=False)
        checkpoint = torch.load(model_path, map_location=self.device)

        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint)

        self.model.to(self.device)
        self.model.eval()

        # Get transform
        transforms_dict = get_data_transforms(image_size=128)
        self.transform = transforms_dict['val']

        self.threshold = threshold
        print(f"Face Verifier loaded from: {model_path}")
        print(f"Device: {self.device}")
        if threshold is not None:
            print(f"Verification threshold: {threshold:.4f}")

    def get_embedding(self, image_path):
        """Extract embedding from image"""
        if isinstance(image_path, str):
            image = Image.open(image_path).convert('RGB')
        else:
            image = image_path  # Already PIL Image

        image_tensor = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            if hasattr(self.model, 'get_embedding'):
                embedding = self.model.get_embedding(image_tensor)
            else:
                embedding = self.model(image_tensor)

        return embedding.cpu().numpy()[0]

    def compute_distance(self, embedding1, embedding2, metric='cosine'):
        """
        Compute distance between two embeddings

        Args:
            embedding1: First embedding
            embedding2: Second embedding
            metric: Distance metric ('cosine', 'euclidean', 'dot')

        Returns:
            Distance value
        """
        if isinstance(embedding1, np.ndarray):
            embedding1 = torch.from_numpy(embedding1)
        if isinstance(embedding2, np.ndarray):
            embedding2 = torch.from_numpy(embedding2)

        if metric == 'cosine':
            # Cosine distance (1 - cosine_similarity)
            distance = 1 - F.cosine_similarity(embedding1.unsqueeze(0),
                                              embedding2.unsqueeze(0)).item()
        elif metric == 'euclidean':
            distance = torch.norm(embedding1 - embedding2).item()
        elif metric == 'dot':
            distance = -torch.dot(embedding1, embedding2).item()
        else:
            raise ValueError(f"Unknown metric: {metric}")

        return distance

    def verify(self, image1_path, image2_path, metric='cosine'):
        """
        Verify if two images belong to the same person

        Args:
            image1_path: Path to first image
            image2_path: Path to second image
            metric: Distance metric

        Returns:
            Dictionary with verification result
        """
        # Get embeddings
        emb1 = self.get_embedding(image1_path)
        emb2 = self.get_embedding(image2_path)

        # Compute distance
        distance = self.compute_distance(emb1, emb2, metric)

        # Verify
        if self.threshold is None:
            verified = None  # Cannot verify without threshold
        else:
            verified = distance < self.threshold

        return {
            'distance': distance,
            'verified': verified,
            'threshold': self.threshold,
            'metric': metric
        }

    def calibrate_threshold(self, val_loader, metric='cosine', target_far=0.01):
        """
        Calibrate verification threshold using validation data

        Args:
            val_loader: Validation data loader
            metric: Distance metric
            target_far: Target False Accept Rate

        Returns:
            Calibrated threshold
        """
        print("\nCalibrating verification threshold...")

        # Collect embeddings
        all_embeddings = []
        all_labels = []

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(self.device)

                if hasattr(self.model, 'get_embedding'):
                    embeddings = self.model.get_embedding(images)
                else:
                    embeddings = self.model(images)

                all_embeddings.append(embeddings.cpu().numpy())
                all_labels.extend(labels.numpy())

        all_embeddings = np.vstack(all_embeddings)
        all_labels = np.array(all_labels)

        # Compute distances for same and different pairs
        same_distances = []
        diff_distances = []

        num_samples = len(all_embeddings)
        sample_size = min(1000, num_samples)  # Limit for efficiency

        indices = np.random.choice(num_samples, sample_size, replace=False)

        for i in indices:
            for j in indices:
                if i != j:
                    dist = self.compute_distance(all_embeddings[i],
                                                 all_embeddings[j], metric)

                    if all_labels[i] == all_labels[j]:
                        same_distances.append(dist)
                    else:
                        diff_distances.append(dist)

        same_distances = np.array(same_distances)
        diff_distances = np.array(diff_distances)

        # Compute ROC curve
        y_true = np.concatenate([np.ones(len(same_distances)),
                                np.zeros(len(diff_distances))])
        distances = np.concatenate([same_distances, diff_distances])

        fpr, tpr, thresholds = roc_curve(y_true, -distances)  # Negative for "positive" class
        roc_auc = auc(fpr, tpr)

        # Find threshold for target FAR
        idx = np.argmin(np.abs(fpr - target_far))
        threshold = thresholds[idx]

        self.threshold = threshold

        print(f"Threshold calibrated: {threshold:.4f}")
        print(f"At threshold:")
        print(f"  FAR (False Accept Rate): {fpr[idx]*100:.2f}%")
        print(f"  TAR (True Accept Rate): {tpr[idx]*100:.2f}%")
        print(f"  ROC AUC: {roc_auc:.4f}")

        return threshold, {' fpr': fpr, 'tpr': tpr, 'thresholds': thresholds,
                'roc_auc': roc_auc, 'same_distances': same_distances,
                'diff_distances': diff_distances}


class FaceIdentifier:
    """
    Face Identification System (1:N matching)
    Identifies which person in a database matches the query face
    """

    def __init__(self, model_path, model_type='resnet50', embedding_dim=512,
                 device=None, database_path=None):
        """
        Args:
            model_path: Path to trained embedding model
            model_type: Type of model architecture
            embedding_dim: Dimension of embeddings
            device: Device to use
            database_path: Path to face database file
        """
        if device is None:
            self.device = torch.device(torch.accelerator.current_accelerator() if torch.accelerator.is_available() else 'cpu')
        else:
            self.device = device

        # Load model
        self.model = create_embedding_model(model_type, embedding_dim, pretrained=False)
        checkpoint = torch.load(model_path, map_location=self.device)

        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint)

        self.model.to(self.device)
        self.model.eval()

        # Get transform
        transforms_dict = get_data_transforms(image_size=128)
        self.transform = transforms_dict['val']

        # Face database
        self.database = {}  # person_id -> list of embeddings
        self.person_names = {}  # person_id -> name

        if database_path and os.path.exists(database_path):
            self.load_database(database_path)

        print(f"Face Identifier loaded from: {model_path}")
        print(f"Device: {self.device}")
        print(f"Database size: {len(self.database)} persons")

    def get_embedding(self, image_path):
        """Extract embedding from image"""
        if isinstance(image_path, str):
            image = Image.open(image_path).convert('RGB')
        else:
            image = image_path

        image_tensor = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            if hasattr(self.model, 'get_embedding'):
                embedding = self.model.get_embedding(image_tensor)
            else:
                embedding = self.model(image_tensor)

        return embedding.cpu().numpy()[0]

    def add_person(self, person_id, image_paths, person_name=None):
        """
        Add a person to the database

        Args:
            person_id: Unique identifier for the person
            image_paths: List of image paths for this person
            person_name: Optional name for the person
        """
        embeddings = []

        for img_path in image_paths:
            emb = self.get_embedding(img_path)
            embeddings.append(emb)

        self.database[person_id] = embeddings

        if person_name:
            self.person_names[person_id] = person_name
        else:
            self.person_names[person_id] = f"Person {person_id}"

        print(f"Added {len(embeddings)} embeddings for {self.person_names[person_id]}")

    def identify(self, image_path, metric='cosine', top_k=5, threshold=None):
        """
        Identify person in the image

        Args:
            image_path: Path to query image
            metric: Distance metric
            top_k: Return top-k matches
            threshold: Distance threshold for unknown detection

        Returns:
            List of (person_id, distance, person_name) tuples
        """
        # Get query embedding
        query_emb = self.get_embedding(image_path)

        # Compute distances to all persons in database
        distances = []

        for person_id, embeddings in self.database.items():
            # Average embedding for this person
            person_emb = np.mean(embeddings["embeddings"], axis=0)

            # Compute distance
            if metric == 'cosine':
                dist = 1 - np.dot(query_emb, person_emb) / \
                       (np.linalg.norm(query_emb) * np.linalg.norm(person_emb))
            elif metric == 'euclidean':
                dist = np.linalg.norm(query_emb - person_emb)
            else:
                raise ValueError(f"Unknown metric: {metric}")

            distances.append((person_id, dist))

        # Sort by distance
        distances.sort(key=lambda x: x[1])

        # Apply threshold for unknown detection
        if threshold is not None:
            if len(distances) == 0 or distances[0][1] > threshold:
                return [('unknown', distances[0][1] if distances else float('inf'), 'Unknown')]

        # Return top-k
        return distances[:top_k]

    def save_database(self, save_path):
        """Save face database to file"""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        data = {
            'database': self.database,
            'person_names': self.person_names
        }

        with open(save_path, 'wb') as f:
            pickle.dump(data, f)

        print(f"Database saved to: {save_path}")

    def load_database(self, load_path):
        """Load face database from file"""
        with open(load_path, 'rb') as f:
            data = pickle.load(f)

        self.database = data['database']
        self.person_names = list(data['database'].keys())

        print(f"Database loaded from: {load_path}")
        print(f"Loaded {len(self.database)} persons")


if __name__ == "__main__":
    print("Face Verification and Identification System")
    print("=" * 70)
    print("\nNote: This test requires a trained embedding model.")
    print("Train a model first using train_metric_learning.py")
    print("\nExample usage:")
    print("\n1. Face Verification:")
    print("```python")
    print("verifier = FaceVerifier('models_metric/best_model.pth')")
    print("result = verifier.verify('image1.jpg', 'image2.jpg')")
    print("print(f'Same person: {result[\"verified\"]}')")
    print("```")
    print("\n2. Face Identification:")
    print("```python")
    print("identifier = FaceIdentifier('models_metric/best_model.pth')")
    print("identifier.add_person('person1', ['person1_img1.jpg', 'person1_img2.jpg'])")
    print("matches = identifier.identify('query.jpg', top_k=3)")
    print(f"print('Top match:', matches[0])")
    print("```")