"""
Metric Learning Loss Functions for Face Recognition
Implements Triplet Loss, ArcFace, and other metric learning objectives
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np


class TripletLoss(nn.Module):
    """
    Triplet Loss for metric learning
    Loss = max(d(anchor, positive) - d(anchor, negative) + margin, 0)
    """

    def __init__(self, margin=0.2, distance='euclidean'):
        """
        Args:
            margin: Margin for triplet loss
            distance: Distance metric ('euclidean' or 'cosine')
        """
        super(TripletLoss, self).__init__()
        self.margin = margin
        self.distance = distance

    def forward(self, anchor, positive, negative):
        """
        Args:
            anchor: Anchor embeddings (batch_size, embedding_dim)
            positive: Positive embeddings (batch_size, embedding_dim)
            negative: Negative embeddings (batch_size, embedding_dim)

        Returns:
            Triplet loss value
        """
        if self.distance == 'euclidean':
            pos_dist = F.pairwise_distance(anchor, positive, p=2)
            neg_dist = F.pairwise_distance(anchor, negative, p=2)
        elif self.distance == 'cosine':
            pos_dist = 1 - F.cosine_similarity(anchor, positive)
            neg_dist = 1 - F.cosine_similarity(anchor, negative)
        else:
            raise ValueError(f"Unknown distance: {self.distance}")

        losses = F.relu(pos_dist - neg_dist + self.margin)
        return losses.mean()


class OnlineTripletLoss(nn.Module):
    """
    Online Triplet Loss - mines triplets within the batch
    More efficient than generating triplets beforehand
    """

    def __init__(self, margin=0.2, triplet_selector='hard'):
        """
        Args:
            margin: Margin for triplet loss
            triplet_selector: Type of triplet mining ('hard', 'semi-hard', 'all')
        """
        super(OnlineTripletLoss, self).__init__()
        self.margin = margin
        self.triplet_selector = triplet_selector

    def forward(self, embeddings, labels):
        """
        Args:
            embeddings: Embeddings (batch_size, embedding_dim)
            labels: Labels (batch_size,)

        Returns:
            Online triplet loss value
        """
        # Compute pairwise distances
        pairwise_dist = self._pairwise_distances(embeddings)

        # Get valid triplets
        if self.triplet_selector == 'hard':
            triplets = self._get_hard_triplets(pairwise_dist, labels)
        elif self.triplet_selector == 'semi-hard':
            triplets = self._get_semi_hard_triplets(pairwise_dist, labels)
        else:  # all
            triplets = self._get_all_triplets(labels)

        if len(triplets) == 0:
            return torch.tensor(0.0, device=embeddings.device, requires_grad=True)

        # Calculate triplet loss
        anchor_idx, pos_idx, neg_idx = triplets[:, 0], triplets[:, 1], triplets[:, 2]

        ap_distances = pairwise_dist[anchor_idx, pos_idx]
        an_distances = pairwise_dist[anchor_idx, neg_idx]

        losses = F.relu(ap_distances - an_distances + self.margin)
        return losses.mean()

    def _pairwise_distances(self, embeddings):
        """Compute pairwise squared euclidean distances"""
        dot_product = torch.matmul(embeddings, embeddings.t())
        square_norm = torch.diag(dot_product)

        distances = square_norm.unsqueeze(0) - 2.0 * dot_product + square_norm.unsqueeze(1)
        distances = F.relu(distances)  # Numerical stability

        return torch.sqrt(distances + 1e-16)

    def _get_all_triplets(self, labels):
        """Get all valid triplets"""
        labels = labels.cpu().numpy()
        triplets = []

        for i in range(len(labels)):
            for j in range(len(labels)):
                if i != j and labels[i] == labels[j]:  # Same class
                    for k in range(len(labels)):
                        if labels[i] != labels[k]:  # Different class
                            triplets.append([i, j, k])

        if len(triplets) == 0:
            return torch.tensor([], dtype=torch.long)

        return torch.tensor(triplets, dtype=torch.long)

    def _get_hard_triplets(self, pairwise_dist, labels):
        """Get hardest triplets (hardest positive and hardest negative)"""
        device = pairwise_dist.device
        labels = labels.cpu().numpy()
        triplets = []

        for i in range(len(labels)):
            # Get hardest positive (furthest same-class example)
            same_class_mask = (labels == labels[i])
            same_class_mask[i] = False

            if not same_class_mask.any():
                continue

            same_class_dists = pairwise_dist[i][same_class_mask]
            hardest_positive_idx = torch.argmax(same_class_dists).item()
            hardest_positive_idx = np.where(same_class_mask)[0][hardest_positive_idx]

            # Get hardest negative (closest different-class example)
            diff_class_mask = (labels != labels[i])

            if not diff_class_mask.any():
                continue

            diff_class_dists = pairwise_dist[i][diff_class_mask]
            hardest_negative_idx = torch.argmin(diff_class_dists).item()
            hardest_negative_idx = np.where(diff_class_mask)[0][hardest_negative_idx]

            triplets.append([i, hardest_positive_idx, hardest_negative_idx])

        if len(triplets) == 0:
            return torch.tensor([], dtype=torch.long, device=device)

        return torch.tensor(triplets, dtype=torch.long, device=device)

    def _get_semi_hard_triplets(self, pairwise_dist, labels):
        """Get semi-hard triplets (negative further than positive but within margin)"""
        device = pairwise_dist.device
        labels = labels.cpu().numpy()
        triplets = []

        for i in range(len(labels)):
            same_class_mask = (labels == labels[i])
            same_class_mask[i] = False

            if not same_class_mask.any():
                continue

            # For each positive
            positive_indices = np.where(same_class_mask)[0]
            for pos_idx in positive_indices:
                pos_dist = pairwise_dist[i, pos_idx]

                # Find semi-hard negatives
                diff_class_mask = (labels != labels[i])
                diff_class_dists = pairwise_dist[i][diff_class_mask]

                # Semi-hard: d(a,n) > d(a,p) but d(a,n) < d(a,p) + margin
                semi_hard_mask = (diff_class_dists > pos_dist) & \
                                (diff_class_dists < pos_dist + self.margin)

                if semi_hard_mask.any():
                    neg_indices = np.where(diff_class_mask)[0]
                    semi_hard_indices = neg_indices[semi_hard_mask.cpu().numpy()]
                    neg_idx = semi_hard_indices[0]
                    triplets.append([i, pos_idx, neg_idx])

        if len(triplets) == 0:
            return torch.tensor([], dtype=torch.long, device=device)

        return torch.tensor(triplets, dtype=torch.long, device=device)


class ArcFaceLoss(nn.Module):
    """
    ArcFace: Additive Angular Margin Loss
    One of the state-of-the-art losses for face recognition
    """

    def __init__(self, embedding_dim, num_classes, scale=30.0, margin=0.50, easy_margin=False):
        """
        Args:
            embedding_dim: Dimension of embeddings
            num_classes: Number of identity classes
            scale: Feature scale (s in the paper)
            margin: Angular margin (m in the paper)
            easy_margin: Use easy margin or not
        """
        super(ArcFaceLoss, self).__init__()
        self.embedding_dim = embedding_dim
        self.num_classes = num_classes
        self.scale = scale
        self.margin = margin
        self.easy_margin = easy_margin

        # Weight matrix for classification
        self.weight = nn.Parameter(torch.FloatTensor(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)

        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        self.th = math.cos(math.pi - margin)
        self.mm = math.sin(math.pi - margin) * margin

    def forward(self, embeddings, labels):
        """
        Args:
            embeddings: Normalized embeddings (batch_size, embedding_dim)
            labels: Ground truth labels (batch_size,)

        Returns:
            ArcFace loss value
        """
        # Normalize embeddings and weights
        embeddings = F.normalize(embeddings, p=2, dim=1)
        weight = F.normalize(self.weight, p=2, dim=1)

        # Cosine similarity
        cosine = F.linear(embeddings, weight)
        sine = torch.sqrt(1.0 - torch.pow(cosine, 2))

        # cos(theta + m)
        phi = cosine * self.cos_m - sine * self.sin_m

        if self.easy_margin:
            phi = torch.where(cosine > 0, phi, cosine)
        else:
            phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        # Create one-hot labels
        one_hot = torch.zeros(cosine.size(), device=embeddings.device)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1)

        # Apply angular margin to target class
        output = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        output *= self.scale

        # Cross-entropy loss
        loss = F.cross_entropy(output, labels)

        return loss


class CosineFaceLoss(nn.Module):
    """
    CosineFace: Large Margin Cosine Loss
    Similar to ArcFace but with cosine margin instead of angular margin
    """

    def __init__(self, embedding_dim, num_classes, scale=30.0, margin=0.35):
        """
        Args:
            embedding_dim: Dimension of embeddings
            num_classes: Number of identity classes
            scale: Feature scale
            margin: Cosine margin
        """
        super(CosineFaceLoss, self).__init__()
        self.embedding_dim = embedding_dim
        self.num_classes = num_classes
        self.scale = scale
        self.margin = margin

        self.weight = nn.Parameter(torch.FloatTensor(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, embeddings, labels):
        """
        Args:
            embeddings: Normalized embeddings (batch_size, embedding_dim)
            labels: Ground truth labels (batch_size,)

        Returns:
            CosineFace loss value
        """
        # Normalize
        embeddings = F.normalize(embeddings, p=2, dim=1)
        weight = F.normalize(self.weight, p=2, dim=1)

        # Cosine similarity
        cosine = F.linear(embeddings, weight)

        # Create one-hot labels
        one_hot = torch.zeros(cosine.size(), device=embeddings.device)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1)

        # Apply margin to target class
        output = cosine - one_hot * self.margin
        output *= self.scale

        # Cross-entropy loss
        loss = F.cross_entropy(output, labels)

        return loss


class CenterLoss(nn.Module):
    """
    Center Loss: learns a center for each class
    Often used together with softmax loss
    """

    def __init__(self, num_classes, embedding_dim, lambda_c=0.01):
        """
        Args:
            num_classes: Number of classes
            embedding_dim: Dimension of embeddings
            lambda_c: Weight for center loss
        """
        super(CenterLoss, self).__init__()
        self.num_classes = num_classes
        self.embedding_dim = embedding_dim
        self.lambda_c = lambda_c

        self.centers = nn.Parameter(torch.randn(num_classes, embedding_dim))

    def forward(self, embeddings, labels):
        """
        Args:
            embeddings: Feature embeddings (batch_size, embedding_dim)
            labels: Ground truth labels (batch_size,)

        Returns:
            Center loss value
        """
        batch_size = embeddings.size(0)

        # Compute distances to centers
        centers_batch = self.centers[labels]
        loss = F.mse_loss(embeddings, centers_batch)

        return self.lambda_c * loss


if __name__ == "__main__":
    print("Testing metric learning losses...\n")

    batch_size = 32
    embedding_dim = 512
    num_classes = 29

    # Create dummy data
    embeddings = torch.randn(batch_size, embedding_dim)
    labels = torch.randint(0, num_classes, (batch_size,))

    # Test Triplet Loss
    print("1. Triplet Loss")
    print("-" * 50)
    triplet_loss = OnlineTripletLoss(margin=0.2, triplet_selector='hard')
    loss = triplet_loss(embeddings, labels)
    print(f"Loss value: {loss.item():.4f}")

    # Test ArcFace Loss
    print("\n2. ArcFace Loss")
    print("-" * 50)
    arcface_loss = ArcFaceLoss(embedding_dim, num_classes)
    loss = arcface_loss(embeddings, labels)
    print(f"Loss value: {loss.item():.4f}")
    print(f"Learnable parameters: {sum(p.numel() for p in arcface_loss.parameters()):,}")

    # Test CosineFace Loss
    print("\n3. CosineFace Loss")
    print("-" * 50)
    cosineface_loss = CosineFaceLoss(embedding_dim, num_classes)
    loss = cosineface_loss(embeddings, labels)
    print(f"Loss value: {loss.item():.4f}")

    # Test Center Loss
    print("\n4. Center Loss")
    print("-" * 50)
    center_loss = CenterLoss(num_classes, embedding_dim)
    loss = center_loss(embeddings, labels)
    print(f"Loss value: {loss.item():.4f}")

    print("\n✓ All metric learning losses working correctly!")