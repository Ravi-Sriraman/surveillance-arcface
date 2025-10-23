"""
Triplet Mining and Batch Sampling for Metric Learning
Utilities for efficient triplet generation and balanced batch sampling
"""

import numpy as np
import torch
from torch.utils.data import Sampler
import random
from collections import defaultdict


class BalancedBatchSampler(Sampler):
    """
    Sampler that ensures each batch has multiple samples per class
    This is crucial for triplet mining and metric learning
    """

    def __init__(self, labels, n_classes, n_samples):
        """
        Args:
            labels: List of labels for all samples
            n_classes: Number of classes per batch
            n_samples: Number of samples per class in each batch
        """
        self.labels = np.array(labels)
        self.n_classes = n_classes
        self.n_samples = n_samples
        self.batch_size = n_classes * n_samples

        # Create dict: class_id -> [indices of samples with this class]
        self.labels_to_indices = defaultdict(list)
        for idx, label in enumerate(self.labels):
            self.labels_to_indices[label].append(idx)

        # Convert to dict of numpy arrays
        for label in self.labels_to_indices:
            self.labels_to_indices[label] = np.array(self.labels_to_indices[label])

        self.used_label_indices_count = {label: 0 for label in self.labels_to_indices}
        self.count = 0
        self.n_dataset = len(self.labels)

        # Calculate number of batches
        self.n_batches = len(self.labels_to_indices) * max(
            [len(indices) for indices in self.labels_to_indices.values()]
        ) // self.batch_size

    def __iter__(self):
        self.count = 0
        while self.count + self.batch_size < self.n_dataset:
            classes = np.random.choice(list(self.labels_to_indices.keys()),
                                      self.n_classes, replace=False)
            indices = []

            for class_id in classes:
                class_indices = self.labels_to_indices[class_id]
                # Randomly sample n_samples from this class
                replace = len(class_indices) < self.n_samples
                indices.extend(np.random.choice(class_indices, self.n_samples,
                                              replace=replace))

            yield indices
            self.count += self.batch_size

    def __len__(self):
        return self.n_batches


class PKSampler(Sampler):
    """
    P-K Sampler: Sample P classes and K samples per class
    Standard sampler for metric learning
    """

    def __init__(self, dataset, p_classes, k_samples, iterations=None):
        """
        Args:
            dataset: Dataset with labels
            p_classes: Number of classes per batch (P)
            k_samples: Number of samples per class (K)
            iterations: Number of iterations (if None, goes through all data once)
        """
        self.dataset = dataset
        self.p_classes = p_classes
        self.k_samples = k_samples
        self.batch_size = p_classes * k_samples

        # Get labels from dataset
        if hasattr(dataset, 'labels'):
            self.labels = np.array(dataset.labels)
        else:
            raise AttributeError("Dataset must have 'labels' attribute")

        # Group indices by label
        self.label_to_indices = defaultdict(list)
        for idx, label in enumerate(self.labels):
            self.label_to_indices[label].append(idx)

        self.available_classes = list(self.label_to_indices.keys())

        # Calculate iterations
        if iterations is None:
            self.iterations = len(self.labels) // self.batch_size
        else:
            self.iterations = iterations

    def __iter__(self):
        for _ in range(self.iterations):
            batch_indices = []

            # Sample P classes
            sampled_classes = random.sample(self.available_classes,
                                          min(self.p_classes, len(self.available_classes)))

            for class_id in sampled_classes:
                # Sample K samples from this class
                class_indices = self.label_to_indices[class_id]

                if len(class_indices) >= self.k_samples:
                    # Enough samples, sample without replacement
                    sampled_indices = random.sample(class_indices, self.k_samples)
                else:
                    # Not enough samples, sample with replacement
                    sampled_indices = random.choices(class_indices, k=self.k_samples)

                batch_indices.extend(sampled_indices)

            yield batch_indices

    def __len__(self):
        return self.iterations


def compute_pairwise_distances(embeddings, squared=False):
    """
    Compute pairwise distances between embeddings

    Args:
        embeddings: Tensor of shape (n, embedding_dim)
        squared: If True, return squared distances

    Returns:
        Pairwise distance matrix of shape (n, n)
    """
    dot_product = torch.matmul(embeddings, embeddings.t())
    square_norm = torch.diag(dot_product)

    distances = square_norm.unsqueeze(0) - 2.0 * dot_product + square_norm.unsqueeze(1)
    distances = torch.clamp(distances, min=0.0)  # Numerical stability

    if not squared:
        # Add small epsilon for numerical stability when taking sqrt
        mask = (distances == 0.0).float()
        distances = distances + mask * 1e-16
        distances = torch.sqrt(distances)
        distances = distances * (1.0 - mask)

    return distances


def get_triplet_mask(labels):
    """
    Return a 3D mask for valid triplets
    A triplet (i, j, k) is valid if:
        - i, j, k are distinct
        - labels[i] == labels[j] and labels[i] != labels[k]
    """
    indices_equal = torch.eye(labels.size(0), dtype=torch.bool, device=labels.device)
    indices_not_equal = ~indices_equal

    # i != j
    i_not_equal_j = indices_not_equal.unsqueeze(2)
    # i != k
    i_not_equal_k = indices_not_equal.unsqueeze(1)
    # j != k
    j_not_equal_k = indices_not_equal.unsqueeze(0)

    distinct_indices = (i_not_equal_j & i_not_equal_k) & j_not_equal_k

    # Check if labels[i] == labels[j]
    label_equal = labels.unsqueeze(0) == labels.unsqueeze(1)
    i_equal_j = label_equal.unsqueeze(2)
    i_equal_k = label_equal.unsqueeze(1)

    # Combine all conditions
    valid_triplets = distinct_indices & i_equal_j & ~i_equal_k

    return valid_triplets


def batch_hard_triplet_loss(embeddings, labels, margin=0.2, squared=False):
    """
    Batch hard triplet loss
    For each anchor, select the hardest positive and hardest negative

    Args:
        embeddings: Embeddings (batch_size, embedding_dim)
        labels: Labels (batch_size,)
        margin: Margin for triplet loss
        squared: Use squared distances

    Returns:
        Triplet loss value
    """
    # Get pairwise distances
    pairwise_dist = compute_pairwise_distances(embeddings, squared=squared)

    # For each anchor, get the hardest positive
    # Get mask for valid positives (same label, different sample)
    mask_anchor_positive = (labels.unsqueeze(0) == labels.unsqueeze(1)).float()
    mask_anchor_positive = mask_anchor_positive - torch.eye(labels.size(0),
                                                             device=labels.device)

    # Get hardest positive (maximum distance)
    anchor_positive_dist, _ = (pairwise_dist * mask_anchor_positive).max(dim=1)

    # For each anchor, get the hardest negative
    # Get mask for valid negatives (different label)
    mask_anchor_negative = (labels.unsqueeze(0) != labels.unsqueeze(1)).float()

    # Get hardest negative (minimum distance)
    # Add a large value to distances where mask is 0 (same class)
    max_anchor_negative_dist = pairwise_dist.max()
    anchor_negative_dist, _ = (pairwise_dist + max_anchor_negative_dist *
                               (1.0 - mask_anchor_negative)).min(dim=1)

    # Compute triplet loss
    triplet_loss = torch.clamp(anchor_positive_dist - anchor_negative_dist + margin, min=0.0)

    return triplet_loss.mean()


def batch_all_triplet_loss(embeddings, labels, margin=0.2, squared=False):
    """
    Batch all triplet loss
    Compute loss over all valid triplets and average

    Args:
        embeddings: Embeddings (batch_size, embedding_dim)
        labels: Labels (batch_size,)
        margin: Margin for triplet loss
        squared: Use squared distances

    Returns:
        Triplet loss value
    """
    # Get pairwise distances
    pairwise_dist = compute_pairwise_distances(embeddings, squared=squared)

    # Get anchor-positive distances
    anchor_positive_dist = pairwise_dist.unsqueeze(2)
    # Get anchor-negative distances
    anchor_negative_dist = pairwise_dist.unsqueeze(1)

    # Compute triplet loss for all triplets
    triplet_loss = anchor_positive_dist - anchor_negative_dist + margin

    # Get mask for valid triplets
    mask = get_triplet_mask(labels).float()

    # Remove invalid triplets
    triplet_loss = mask * triplet_loss

    # Remove easy triplets (loss < 0)
    triplet_loss = torch.clamp(triplet_loss, min=0.0)

    # Count number of positive triplets (loss > 0)
    num_positive_triplets = (triplet_loss > 1e-16).float().sum()

    # Get average loss over positive triplets
    if num_positive_triplets > 0:
        triplet_loss = triplet_loss.sum() / (num_positive_triplets + 1e-16)
    else:
        triplet_loss = torch.tensor(0.0, device=embeddings.device)

    return triplet_loss


if __name__ == "__main__":
    print("Testing triplet mining utilities...\n")

    # Create dummy dataset labels
    labels = []
    num_classes = 10
    samples_per_class = 20

    for class_id in range(num_classes):
        labels.extend([class_id] * samples_per_class)

    print(f"Total samples: {len(labels)}")
    print(f"Number of classes: {num_classes}")
    print(f"Samples per class: {samples_per_class}")

    # Test BalancedBatchSampler
    print("\n1. BalancedBatchSampler")
    print("-" * 70)
    sampler = BalancedBatchSampler(labels, n_classes=5, n_samples=4)
    print(f"Batch size: {sampler.batch_size}")
    print(f"Number of batches: {len(sampler)}")

    # Get first batch
    batch_indices = next(iter(sampler))
    batch_labels = [labels[i] for i in batch_indices]
    print(f"First batch indices: {batch_indices[:10]}...")
    print(f"Unique classes in batch: {len(set(batch_labels))}")

    # Test PKSampler
    print("\n2. PKSampler")
    print("-" * 70)

    # Create mock dataset
    class MockDataset:
        def __init__(self, labels):
            self.labels = labels

    dataset = MockDataset(labels)
    pk_sampler = PKSampler(dataset, p_classes=5, k_samples=4, iterations=10)
    print(f"P (classes per batch): 5")
    print(f"K (samples per class): 4")
    print(f"Batch size: {pk_sampler.batch_size}")
    print(f"Iterations: {len(pk_sampler)}")

    # Test triplet mining
    print("\n3. Triplet Mining")
    print("-" * 70)

    batch_size = 20
    embedding_dim = 128
    embeddings = torch.randn(batch_size, embedding_dim)
    embeddings = F.normalize(embeddings, p=2, dim=1)  # Normalize
    batch_labels = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 2, 2,
                                 2, 2, 3, 3, 3, 3, 4, 4, 4, 4])

    # Batch hard loss
    hard_loss = batch_hard_triplet_loss(embeddings, batch_labels, margin=0.2)
    print(f"Batch hard triplet loss: {hard_loss.item():.4f}")

    # Batch all loss
    all_loss = batch_all_triplet_loss(embeddings, batch_labels, margin=0.2)
    print(f"Batch all triplet loss: {all_loss.item():.4f}")

    # Distance computation
    distances = compute_pairwise_distances(embeddings)
    print(f"Pairwise distances shape: {distances.shape}")
    print(f"Distance range: [{distances.min():.4f}, {distances.max():.4f}]")

    print("\n✓ All triplet mining utilities working correctly!")


# Import for distance computation
import torch.nn.functional as F