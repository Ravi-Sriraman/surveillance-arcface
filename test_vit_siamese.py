"""
Test script for ViT-Siamese model
Verifies the model works correctly before integration
"""

import torch
from embedding_model import create_embedding_model, count_parameters

def test_vit_siamese():
    """Test ViT-Siamese model"""
    print("Testing ViT-Siamese Model\n")
    print("=" * 70)

    # Test parameters
    batch_size = 4
    embedding_dim = 512

    # Different input sizes for ViT (ViT expects 224x224)
    input_sizes = [
        (3, 128, 128),  # Original size (will be resized by ViT)
        (3, 224, 224),  # ViT native size
    ]

    # Test different ViT variants
    vit_models = ['vit_tiny', 'vit_small']  # Start with smaller models

    for model_type in vit_models:
        print(f"\n{'=' * 70}")
        print(f"Testing: {model_type.upper()}")
        print('=' * 70)

        try:
            # Create model
            print(f"\n1. Creating {model_type} model...")
            model = create_embedding_model(
                model_type=model_type,
                embedding_dim=embedding_dim,
                pretrained=False  # Use False for testing to avoid downloading
            )

            # Count parameters
            num_params = count_parameters(model)
            print(f"   Model parameters: {num_params:,}")

            # Test with different input sizes
            for img_size in input_sizes:
                print(f"\n2. Testing with input size: {img_size}")
                input_tensor = torch.randn(batch_size, *img_size)

                # Forward pass
                model.eval()
                with torch.no_grad():
                    embeddings = model(input_tensor)

                print(f"   Input shape: {input_tensor.shape}")
                print(f"   Embedding shape: {embeddings.shape}")
                print(f"   Expected shape: ({batch_size}, {embedding_dim})")

                # Verify output shape
                assert embeddings.shape == (batch_size, embedding_dim), \
                    f"Expected shape ({batch_size}, {embedding_dim}), got {embeddings.shape}"

                # Verify normalization
                norms = torch.norm(embeddings, dim=1)
                is_normalized = torch.allclose(norms, torch.ones(batch_size), atol=1e-5)
                print(f"   Embeddings normalized: {is_normalized}")
                assert is_normalized, "Embeddings are not properly normalized"

            # Test Siamese-specific methods
            print(f"\n3. Testing Siamese-specific methods...")
            img1 = torch.randn(batch_size, 3, 224, 224)
            img2 = torch.randn(batch_size, 3, 224, 224)

            with torch.no_grad():
                # Test forward_pair
                emb1, emb2 = model.forward_pair(img1, img2)
                print(f"   forward_pair output shapes: {emb1.shape}, {emb2.shape}")

                # Test compute_similarity with cosine
                similarity_cosine = model.compute_similarity(img1, img2, metric='cosine')
                print(f"   Cosine similarity shape: {similarity_cosine.shape}")
                print(f"   Cosine similarity range: [{similarity_cosine.min():.3f}, {similarity_cosine.max():.3f}]")

                # Test compute_similarity with euclidean
                similarity_euclidean = model.compute_similarity(img1, img2, metric='euclidean')
                print(f"   Euclidean similarity shape: {similarity_euclidean.shape}")
                print(f"   Euclidean similarity range: [{similarity_euclidean.min():.3f}, {similarity_euclidean.max():.3f}]")

            print(f"\n✓ {model_type.upper()} tests passed!")

        except Exception as e:
            print(f"\n✗ {model_type.upper()} test failed: {str(e)}")
            import traceback
            traceback.print_exc()
            return False

    print("\n" + "=" * 70)
    print("✓ All ViT-Siamese tests passed successfully!")
    print("=" * 70)
    return True

if __name__ == "__main__":
    success = test_vit_siamese()
    exit(0 if success else 1)