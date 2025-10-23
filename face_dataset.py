"""
Face Recognition Dataset Module
Handles loading and preprocessing of face images for training and testing
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
from sklearn.model_selection import train_test_split


class FaceRecognitionDataset(Dataset):
    """Custom dataset for face recognition"""

    def __init__(self, root_dir, transform=None, subset_indices=None):
        """
        Args:
            root_dir: Directory with person folders
            transform: Optional transform to be applied on images
            subset_indices: Optional list of indices for train/val/test splits
        """
        self.root_dir = root_dir
        self.transform = transform
        self.images = []
        self.labels = []
        self.person_to_label = {}

        # Load all images and create labels
        person_folders = sorted([d for d in os.listdir(root_dir)
                                if os.path.isdir(os.path.join(root_dir, d)) and d.startswith('person_')])

        for label_id, person_folder in enumerate(person_folders):
            self.person_to_label[person_folder] = label_id
            person_path = os.path.join(root_dir, person_folder)

            for img_name in os.listdir(person_path):
                if img_name.endswith(('.pgm', '.jpg', '.png')):
                    img_path = os.path.join(person_path, img_name)
                    self.images.append(img_path)
                    self.labels.append(label_id)

        # If subset indices provided, filter the dataset
        if subset_indices is not None:
            self.images = [self.images[i] for i in subset_indices]
            self.labels = [self.labels[i] for i in subset_indices]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]

        # Load image (PGM format)
        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        return image, label

    def get_num_classes(self):
        return len(self.person_to_label)


def get_data_transforms(image_size=128):
    """
    Define data augmentation and normalization transforms

    Args:
        image_size: Target image size for resizing

    Returns:
        Dictionary with train and val transforms
    """
    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    return {'train': train_transform, 'val': val_transform}


def create_data_loaders(root_dir, batch_size=32, image_size=128,
                       train_ratio=0.7, val_ratio=0.15, test_ratio=0.15,
                       num_workers=4, random_seed=42):
    """
    Create train, validation, and test data loaders

    Args:
        root_dir: Root directory containing person folders
        batch_size: Batch size for training
        image_size: Image size for resizing
        train_ratio: Proportion of data for training
        val_ratio: Proportion of data for validation
        test_ratio: Proportion of data for testing
        num_workers: Number of workers for data loading
        random_seed: Random seed for reproducibility

    Returns:
        Dictionary containing train, val, and test data loaders
    """
    # Create full dataset to get indices
    full_dataset = FaceRecognitionDataset(root_dir, transform=None)
    num_samples = len(full_dataset)
    indices = list(range(num_samples))

    # Split indices into train, val, test
    train_indices, temp_indices = train_test_split(
        indices, test_size=(1 - train_ratio), random_state=random_seed, shuffle=True
    )

    val_size = val_ratio / (val_ratio + test_ratio)
    val_indices, test_indices = train_test_split(
        temp_indices, test_size=(1 - val_size), random_state=random_seed, shuffle=True
    )

    # Get transforms
    transforms_dict = get_data_transforms(image_size)

    # Create datasets with appropriate transforms
    train_dataset = FaceRecognitionDataset(
        root_dir, transform=transforms_dict['train'], subset_indices=train_indices
    )

    val_dataset = FaceRecognitionDataset(
        root_dir, transform=transforms_dict['val'], subset_indices=val_indices
    )

    test_dataset = FaceRecognitionDataset(
        root_dir, transform=transforms_dict['val'], subset_indices=test_indices
    )

    # Create data loaders
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )

    print(f"Dataset split:")
    print(f"  Training samples: {len(train_indices)}")
    print(f"  Validation samples: {len(val_indices)}")
    print(f"  Test samples: {len(test_indices)}")
    print(f"  Number of classes: {train_dataset.get_num_classes()}")

    return {
        'train': train_loader,
        'val': val_loader,
        'test': test_loader,
        'num_classes': train_dataset.get_num_classes()
    }


if __name__ == "__main__":
    # Test the dataset
    data_dir = "./data/chokepoint/facerecognition"
    loaders = create_data_loaders(data_dir, batch_size=16)

    print("\nTesting data loaders...")
    for images, labels in loaders['train']:
        print(f"Batch shape: {images.shape}")
        print(f"Labels shape: {labels.shape}")
        print(f"Image range: [{images.min():.2f}, {images.max():.2f}]")
        break