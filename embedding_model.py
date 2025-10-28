"""
Embedding-based Face Recognition Models
Models that output feature embeddings for metric learning
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class EmbeddingNet(nn.Module):
    """Base network for generating embeddings"""

    def __init__(self, embedding_dim=512):
        super(EmbeddingNet, self).__init__()
        self.embedding_dim = embedding_dim

    def forward(self, x):
        raise NotImplementedError

    def get_embedding(self, x):
        return self.forward(x)




class ResNetEmbedding(EmbeddingNet):
    """ResNet-50 based embedding network"""

    def __init__(self, embedding_dim=512, pretrained=True):
        super(ResNetEmbedding, self).__init__(embedding_dim)

        # Load pretrained ResNet-50
        self.backbone = models.resnet50(pretrained=pretrained)
        feature_dim = 2048

        # Remove the final classification layer
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-1])

        # Embedding head
        self.embedding_head = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(feature_dim, embedding_dim),
            nn.BatchNorm1d(embedding_dim)
        )

    def forward(self, x):
        x = self.backbone(x)
        x = x.view(x.size(0), -1)
        x = self.embedding_head(x)

        # L2 normalize
        x = F.normalize(x, p=2, dim=1)

        return x






class EmbeddingNetWithClassifier(nn.Module):
    """
    Wrapper that adds a classification head to embedding network
    Useful for training with both metric learning and classification
    """

    def __init__(self, embedding_net, num_classes):
        super(EmbeddingNetWithClassifier, self).__init__()
        self.embedding_net = embedding_net
        self.classifier = nn.Linear(embedding_net.embedding_dim, num_classes)

    def forward(self, x, return_embedding=False):
        embeddings = self.embedding_net(x)

        if return_embedding:
            return embeddings, self.classifier(embeddings)
        else:
            return self.classifier(embeddings)

    def get_embedding(self, x):
        return self.embedding_net(x)


def create_embedding_model(model_type='resnet50', embedding_dim=512,
                          pretrained=True, num_classes=None, **kwargs):
    """
    Factory function to create embedding models

    Args:
        model_type: Type of model (only 'resnet50' supported)
        embedding_dim: Dimension of output embeddings
        pretrained: Use pretrained weights
        num_classes: If provided, adds classification head
        **kwargs: Additional arguments

    Returns:
        Embedding model
    """
    if model_type == 'resnet50':
        embedding_net = ResNetEmbedding(
            embedding_dim=embedding_dim,
            pretrained=pretrained
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}. Only 'resnet50' is supported.")

    # Add classifier if num_classes is provided
    if num_classes is not None:
        return EmbeddingNetWithClassifier(embedding_net, num_classes)
    else:
        return embedding_net


def count_parameters(model):
    """Count trainable parameters"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    print("Testing ResNet-50 embedding model...\n")

    batch_size = 4
    input_tensor = torch.randn(batch_size, 3, 128, 128)
    embedding_dim = 512
    num_classes = 29

    print("RESNET50")
    print("-" * 70)

    # Test embedding model
    model = create_embedding_model('resnet50', embedding_dim=embedding_dim,
                                  pretrained=False)
    embeddings = model(input_tensor)
    params = count_parameters(model)

    print(f"Input shape: {input_tensor.shape}")
    print(f"Embedding shape: {embeddings.shape}")
    print(f"Trainable parameters: {params:,}")
    print(f"Embeddings normalized: {torch.allclose(torch.norm(embeddings, dim=1), torch.ones(batch_size))}")

    # Test with classifier
    model_with_clf = create_embedding_model('resnet50', embedding_dim=embedding_dim,
                                           num_classes=num_classes, pretrained=False)
    output = model_with_clf(input_tensor)
    embeddings_only = model_with_clf.get_embedding(input_tensor)

    print(f"Classification output shape: {output.shape}")
    print(f"Embeddings (via get_embedding) shape: {embeddings_only.shape}")

    print("\n✓ ResNet-50 embedding model working correctly!")