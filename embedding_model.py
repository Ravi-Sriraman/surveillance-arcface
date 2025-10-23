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


class FaceEmbeddingCNN(EmbeddingNet):
    """Custom CNN for face embeddings"""

    def __init__(self, embedding_dim=512, dropout_rate=0.5):
        super(FaceEmbeddingCNN, self).__init__(embedding_dim)

        # Convolutional layers
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(128)

        self.conv5 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(256)
        self.conv6 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.bn6 = nn.BatchNorm2d(256)

        self.conv7 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.bn7 = nn.BatchNorm2d(512)
        self.conv8 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.bn8 = nn.BatchNorm2d(512)

        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(dropout_rate)

        # Fully connected layers for embeddings
        self.fc1 = nn.Linear(512 * 8 * 8, 1024)
        self.bn_fc1 = nn.BatchNorm1d(1024)
        self.fc2 = nn.Linear(1024, embedding_dim)
        self.bn_fc2 = nn.BatchNorm1d(embedding_dim)

    def forward(self, x):
        # Block 1
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)  # 128 -> 64

        # Block 2
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = self.pool(x)  # 64 -> 32

        # Block 3
        x = F.relu(self.bn5(self.conv5(x)))
        x = F.relu(self.bn6(self.conv6(x)))
        x = self.pool(x)  # 32 -> 16

        # Block 4
        x = F.relu(self.bn7(self.conv7(x)))
        x = F.relu(self.bn8(self.conv8(x)))
        x = self.pool(x)  # 16 -> 8

        # Flatten
        x = x.view(x.size(0), -1)

        # Embedding layers
        x = F.relu(self.bn_fc1(self.fc1(x)))
        x = self.dropout(x)
        x = self.bn_fc2(self.fc2(x))

        # L2 normalize embeddings
        x = F.normalize(x, p=2, dim=1)

        return x


class ResNetEmbedding(EmbeddingNet):
    """ResNet-based embedding network"""

    def __init__(self, embedding_dim=512, pretrained=True, backbone='resnet50'):
        super(ResNetEmbedding, self).__init__(embedding_dim)

        # Load pretrained ResNet
        if backbone == 'resnet18':
            self.backbone = models.resnet18(pretrained=pretrained)
            feature_dim = 512
        elif backbone == 'resnet34':
            self.backbone = models.resnet34(pretrained=pretrained)
            feature_dim = 512
        elif backbone == 'resnet50':
            self.backbone = models.resnet50(pretrained=pretrained)
            feature_dim = 2048
        elif backbone == 'resnet101':
            self.backbone = models.resnet101(pretrained=pretrained)
            feature_dim = 2048
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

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


class MobileNetEmbedding(EmbeddingNet):
    """Lightweight MobileNet for mobile deployment"""

    def __init__(self, embedding_dim=512, pretrained=True):
        super(MobileNetEmbedding, self).__init__(embedding_dim)

        # Load MobileNetV2
        mobilenet = models.mobilenet_v2(pretrained=pretrained)
        self.features = mobilenet.features
        self.avgpool = nn.AdaptiveAvgPool2d(1)

        # Embedding head
        self.embedding_head = nn.Sequential(
            nn.Linear(1280, embedding_dim),
            nn.BatchNorm1d(embedding_dim)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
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


def create_embedding_model(model_type='custom_cnn', embedding_dim=512,
                          pretrained=True, num_classes=None, **kwargs):
    """
    Factory function to create embedding models

    Args:
        model_type: Type of model ('custom_cnn', 'resnet18', 'resnet50', 'mobilenet')
        embedding_dim: Dimension of output embeddings
        pretrained: Use pretrained weights
        num_classes: If provided, adds classification head
        **kwargs: Additional arguments

    Returns:
        Embedding model
    """
    if model_type == 'custom_cnn':
        embedding_net = FaceEmbeddingCNN(embedding_dim=embedding_dim, **kwargs)
    elif model_type in ['resnet18', 'resnet34', 'resnet50', 'resnet101']:
        embedding_net = ResNetEmbedding(
            embedding_dim=embedding_dim,
            pretrained=pretrained,
            backbone=model_type
        )
    elif model_type == 'mobilenet':
        embedding_net = MobileNetEmbedding(embedding_dim=embedding_dim, pretrained=pretrained)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    # Add classifier if num_classes is provided
    if num_classes is not None:
        return EmbeddingNetWithClassifier(embedding_net, num_classes)
    else:
        return embedding_net


def count_parameters(model):
    """Count trainable parameters"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    print("Testing embedding models...\n")

    batch_size = 4
    input_tensor = torch.randn(batch_size, 3, 128, 128)
    embedding_dim = 512
    num_classes = 29

    models_to_test = [
        ('custom_cnn', {}),
        ('resnet18', {'pretrained': False}),
        ('resnet50', {'pretrained': False}),
        ('mobilenet', {'pretrained': False})
    ]

    for model_name, kwargs in models_to_test:
        print(f"\n{model_name.upper()}")
        print("-" * 70)

        # Test embedding model
        model = create_embedding_model(model_name, embedding_dim=embedding_dim,
                                      pretrained=False, **kwargs)
        embeddings = model(input_tensor)
        params = count_parameters(model)

        print(f"Input shape: {input_tensor.shape}")
        print(f"Embedding shape: {embeddings.shape}")
        print(f"Trainable parameters: {params:,}")
        print(f"Embeddings normalized: {torch.allclose(torch.norm(embeddings, dim=1), torch.ones(batch_size))}")

        # Test with classifier
        model_with_clf = create_embedding_model(model_name, embedding_dim=embedding_dim,
                                               num_classes=num_classes, pretrained=False, **kwargs)
        output = model_with_clf(input_tensor)
        embeddings_only = model_with_clf.get_embedding(input_tensor)

        print(f"Classification output shape: {output.shape}")
        print(f"Embeddings (via get_embedding) shape: {embeddings_only.shape}")

    print("\n✓ All embedding models working correctly!")