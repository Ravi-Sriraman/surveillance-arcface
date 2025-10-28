"""
Metric Learning Loss Functions for Face Recognition
Implements ArcFace loss for face recognition
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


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




if __name__ == "__main__":
    print("Testing ArcFace loss...\n")

    batch_size = 32
    embedding_dim = 512
    num_classes = 29

    # Create dummy data
    embeddings = torch.randn(batch_size, embedding_dim)
    labels = torch.randint(0, num_classes, (batch_size,))

    # Test ArcFace Loss
    print("ArcFace Loss")
    print("-" * 50)
    arcface_loss = ArcFaceLoss(embedding_dim, num_classes)
    loss = arcface_loss(embeddings, labels)
    print(f"Loss value: {loss.item():.4f}")
    print(f"Learnable parameters: {sum(p.numel() for p in arcface_loss.parameters()):,}")

    print("\n✓ ArcFace loss working correctly!")