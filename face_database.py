"""
Face Database Management System
Build, manage, and query face databases for identification
"""

import os
import json
import pickle
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from embedding_model import create_embedding_model
from face_dataset import get_data_transforms


class FaceDatabase:
    """Manages a database of face embeddings for identification"""

    def __init__(self, model_path=None, model_type='resnet50', embedding_dim=512, device=None):
        """
        Args:
            model_path: Path to trained embedding model
            model_type: Type of model architecture
            embedding_dim: Dimension of embeddings
            device: Device to use
        """
        self.database = {}  # person_id -> {'embeddings': [...], 'metadata': {...}}
        self.embedding_dim = embedding_dim
        self.model_type = model_type

        if device is None:
            self.device = torch.device(torch.accelerator.current_accelerator() if torch.accelerator.is_available() else 'cpu')
        else:
            self.device = device

        # Load model if provided
        if model_path:
            self.load_model(model_path)
        else:
            self.model = None
            self.transform = None

    def load_model(self, model_path):
        """Load embedding extraction model"""
        self.model = create_embedding_model(self.model_type, self.embedding_dim, pretrained=False)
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

        print(f"Model loaded from: {model_path}")

    def get_embedding(self, image_path):
        """Extract embedding from image"""
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")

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

    def add_person(self, person_id, image_paths, metadata=None):
        """
        Add a person to the database

        Args:
            person_id: Unique identifier
            image_paths: List of image paths or single image path
            metadata: Optional metadata dictionary (name, age, etc.)
        """
        if isinstance(image_paths, str):
            image_paths = [image_paths]

        embeddings = []
        for img_path in tqdm(image_paths, desc=f"Processing {person_id}"):
            emb = self.get_embedding(img_path)
            embeddings.append(emb)

        self.database[person_id] = {
            'embeddings': embeddings,
            'metadata': metadata or {},
            'num_images': len(embeddings)
        }

        person_name = metadata.get('name', person_id) if metadata else person_id
        print(f"Added {len(embeddings)} embeddings for {person_name}")

    def build_from_dataset(self, dataset_dir):
        """
        Build database from a directory structure:
        dataset_dir/
            person_0001/
                img1.jpg
                img2.jpg
            person_0002/
                ...
        """
        person_folders = sorted([d for d in os.listdir(dataset_dir)
                               if os.path.isdir(os.path.join(dataset_dir, d))])

        print(f"Found {len(person_folders)} persons in dataset")

        for person_folder in person_folders:
            person_path = os.path.join(dataset_dir, person_folder)
            image_files = [os.path.join(person_path, f)
                          for f in os.listdir(person_path)
                          if f.endswith(('.jpg', '.jpeg', '.png', '.pgm'))]

            if len(image_files) > 0:
                metadata = {'name': person_folder}
                self.add_person(person_folder, image_files, metadata)

        print(f"\nDatabase built with {len(self.database)} persons")

    def search(self, query_embedding, top_k=5, threshold=None, metric='cosine'):
        """
        Search for matches in the database

        Args:
            query_embedding: Query embedding vector
            top_k: Return top-k matches
            threshold: Distance threshold for filtering
            metric: Distance metric ('cosine' or 'euclidean')

        Returns:
            List of (person_id, distance, metadata) tuples
        """
        if len(self.database) == 0:
            return []

        results = []

        for person_id, person_data in self.database.items():
            # Get average embedding
            embeddings = np.array(person_data['embeddings'])
            avg_embedding = np.mean(embeddings, axis=0)

            # Compute distance
            if metric == 'cosine':
                distance = 1 - np.dot(query_embedding, avg_embedding) / \
                          (np.linalg.norm(query_embedding) * np.linalg.norm(avg_embedding))
            elif metric == 'euclidean':
                distance = np.linalg.norm(query_embedding - avg_embedding)
            else:
                raise ValueError(f"Unknown metric: {metric}")

            # Apply threshold
            if threshold is None or distance <= threshold:
                results.append((person_id, distance, person_data['metadata']))

        # Sort by distance
        results.sort(key=lambda x: x[1])

        return results[:top_k]

    def identify_image(self, image_path, top_k=5, threshold=None, metric='cosine'):
        """Identify person in image"""
        query_emb = self.get_embedding(image_path)
        return self.search(query_emb, top_k, threshold, metric)

    def get_statistics(self):
        """Get database statistics"""
        if len(self.database) == 0:
            return {"num_persons": 0, "total_images": 0}

        num_persons = len(self.database)
        total_images = sum(p['num_images'] for p in self.database.values())
        images_per_person = [p['num_images'] for p in self.database.values()]

        stats = {
            'num_persons': num_persons,
            'total_images': total_images,
            'avg_images_per_person': np.mean(images_per_person),
            'min_images_per_person': np.min(images_per_person),
            'max_images_per_person': np.max(images_per_person),
        }

        return stats

    def visualize_embeddings(self, method='tsne', save_path='./results/embedding_visualization.png'):
        """
        Visualize embeddings using dimensionality reduction

        Args:
            method: 'pca' or 'tsne'
            save_path: Path to save visualization
        """
        if len(self.database) == 0:
            print("Database is empty")
            return

        # Collect all embeddings and labels
        all_embeddings = []
        all_labels = []
        all_person_ids = []

        for person_id, person_data in self.database.items():
            embeddings = person_data['embeddings']
            all_embeddings.extend(embeddings)
            all_labels.extend([person_id] * len(embeddings))
            all_person_ids.append(person_id)

        all_embeddings = np.array(all_embeddings)

        # Reduce dimensionality
        if method == 'pca':
            reducer = PCA(n_components=2)
            reduced = reducer.fit_transform(all_embeddings)
            title = f'PCA Visualization ({reducer.explained_variance_ratio_.sum()*100:.1f}% variance)'
        elif method == 'tsne':
            reducer = TSNE(n_components=2, random_state=42)
            reduced = reducer.fit_transform(all_embeddings)
            title = 't-SNE Visualization'
        else:
            raise ValueError(f"Unknown method: {method}")

        # Plot
        plt.figure(figsize=(12, 8))

        # Create color map
        unique_labels = list(set(all_labels))
        colors = plt.cm.rainbow(np.linspace(0, 1, len(unique_labels)))
        label_to_color = {label: colors[i] for i, label in enumerate(unique_labels)}

        for person_id in unique_labels:
            mask = np.array(all_labels) == person_id
            plt.scatter(reduced[mask, 0], reduced[mask, 1],
                       c=[label_to_color[person_id]], label=person_id,
                       alpha=0.6, s=50)

        plt.title(title, fontsize=14)
        plt.xlabel('Component 1')
        plt.ylabel('Component 2')

        # Limit legend entries if too many
        if len(unique_labels) <= 20:
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

        plt.tight_layout()

        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"Embedding visualization saved to: {save_path}")

    def save(self, save_path):
        """Save database to file"""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        data = {
            'database': self.database,
            'embedding_dim': self.embedding_dim,
            'model_type': self.model_type
        }

        with open(save_path, 'wb') as f:
            pickle.dump(data, f)

        stats = self.get_statistics()
        print(f"Database saved to: {save_path}")
        print(f"  Persons: {stats['num_persons']}")
        print(f"  Total images: {stats['total_images']}")

    def load(self, load_path):
        """Load database from file"""
        with open(load_path, 'rb') as f:
            data = pickle.load(f)

        self.database = data['database']
        self.embedding_dim = data.get('embedding_dim', self.embedding_dim)
        self.model_type = data.get('model_type', self.model_type)

        stats = self.get_statistics()
        print(f"Database loaded from: {load_path}")
        print(f"  Persons: {stats['num_persons']}")
        print(f"  Total images: {stats['total_images']}")

    def export_summary(self, save_path):
        """Export database summary to JSON"""
        summary = {
            'num_persons': len(self.database),
            'persons': {}
        }

        for person_id, person_data in self.database.items():
            summary['persons'][person_id] = {
                'num_images': person_data['num_images'],
                'metadata': person_data['metadata']
            }

        with open(save_path, 'w') as f:
            json.dump(summary, f, indent=2)

        print(f"Database summary exported to: {save_path}")


if __name__ == "__main__":
    print("Face Database Management System")
    print("=" * 70)
    print("\nThis module requires a trained embedding model.")
    print("\nExample usage:")
    print("\n1. Build database from dataset:")
    print("```python")
    print("db = FaceDatabase('models_metric/best_model.pth')")
    print("db.build_from_dataset('./data/chokepoint/facerecognition')")
    print("db.save('./face_database.pkl')")
    print("```")
    print("\n2. Search database:")
    print("```python")
    print("db = FaceDatabase('models_metric/best_model.pth')")
    print("db.load('./face_database.pkl')")
    print("results = db.identify_image('query.jpg', top_k=5)")
    print("for person_id, distance, metadata in results:")
    print("    print(f'{person_id}: {distance:.4f}')")
    print("```")