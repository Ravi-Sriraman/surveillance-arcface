"""
Integration test to verify ViT-Siamese works with existing face recognition system
"""

import torch
import numpy as np
from PIL import Image
from embedding_model import create_embedding_model

def test_vit_integration():
    """Test that ViT-Siamese integrates with existing system"""
    print("Testing ViT-Siamese Integration with Face Recognition System")
    print("=" * 70)

    # Test parameters matching the existing system
    embedding_dim = 512
    model_type = 'vit_small'

    print(f"\n1. Creating {model_type} model (embedding_dim={embedding_dim})...")
    model = create_embedding_model(
        model_type=model_type,
        embedding_dim=embedding_dim,
        pretrained=False
    )
    model.eval()
    print("   ✓ Model created successfully")

    # Test that model has required interface methods
    print("\n2. Checking model interface...")
    assert hasattr(model, 'forward'), "Model missing 'forward' method"
    assert hasattr(model, 'get_embedding'), "Model missing 'get_embedding' method"
    assert hasattr(model, 'embedding_dim'), "Model missing 'embedding_dim' attribute"
    print("   ✓ Model has required methods and attributes")

    # Test with 128x128 input (standard for existing system)
    print("\n3. Testing with 128x128 input (system standard)...")
    input_128 = torch.randn(1, 3, 128, 128)
    with torch.no_grad():
        embedding_128 = model(input_128)
    print(f"   Input shape: {input_128.shape}")
    print(f"   Embedding shape: {embedding_128.shape}")
    assert embedding_128.shape == (1, embedding_dim), "Incorrect embedding shape"
    print("   ✓ 128x128 input works correctly")

    # Test with get_embedding method
    print("\n4. Testing get_embedding method...")
    with torch.no_grad():
        embedding_alt = model.get_embedding(input_128)
    assert torch.allclose(embedding_128, embedding_alt), "get_embedding produces different results"
    print("   ✓ get_embedding method works correctly")

    # Test batch processing
    print("\n5. Testing batch processing...")
    batch_input = torch.randn(8, 3, 128, 128)
    with torch.no_grad():
        batch_embeddings = model(batch_input)
    print(f"   Batch input shape: {batch_input.shape}")
    print(f"   Batch embeddings shape: {batch_embeddings.shape}")
    assert batch_embeddings.shape == (8, embedding_dim), "Incorrect batch embedding shape"
    print("   ✓ Batch processing works correctly")

    # Test embedding normalization
    print("\n6. Testing embedding normalization...")
    norms = torch.norm(batch_embeddings, dim=1)
    is_normalized = torch.allclose(norms, torch.ones(8), atol=1e-5)
    print(f"   Embedding norms (should be ~1.0): {norms[:3].tolist()}")
    assert is_normalized, "Embeddings are not L2 normalized"
    print("   ✓ Embeddings are properly normalized")

    # Test distance computation (for face verification)
    print("\n7. Testing distance computation for face verification...")
    emb1 = model(torch.randn(1, 3, 128, 128))
    emb2 = model(torch.randn(1, 3, 128, 128))

    with torch.no_grad():
        # Euclidean distance
        euclidean_dist = torch.norm(emb1 - emb2, p=2, dim=1)
        # Cosine similarity (for normalized embeddings)
        cosine_sim = torch.sum(emb1 * emb2, dim=1)

    print(f"   Euclidean distance: {euclidean_dist.item():.4f}")
    print(f"   Cosine similarity: {cosine_sim.item():.4f}")
    print("   ✓ Distance computation works correctly")

    # Test model state dict (for saving/loading)
    print("\n8. Testing model serialization...")
    state_dict = model.state_dict()
    print(f"   State dict has {len(state_dict)} keys")

    # Save and load model
    import tempfile
    import os
    with tempfile.TemporaryDirectory() as tmpdir:
        save_path = os.path.join(tmpdir, 'test_model.pth')
        torch.save({
            'model_state_dict': state_dict,
            'embedding_dim': embedding_dim,
            'model_type': model_type
        }, save_path)

        # Load model
        checkpoint = torch.load(save_path)
        model_loaded = create_embedding_model(model_type, embedding_dim, pretrained=False)
        model_loaded.load_state_dict(checkpoint['model_state_dict'])
        model_loaded.eval()  # Set to eval mode to avoid BatchNorm issues

        # Verify loaded model produces same results
        with torch.no_grad():
            embedding_original = model(input_128)
            embedding_loaded = model_loaded(input_128)

        assert torch.allclose(embedding_original, embedding_loaded, atol=1e-5), \
            "Loaded model produces different embeddings"

    print("   ✓ Model can be saved and loaded correctly")

    # Test with EmbeddingNetWithClassifier wrapper
    print("\n9. Testing with classifier wrapper (for training)...")
    num_classes = 29  # Example number of classes
    model_with_clf = create_embedding_model(
        model_type=model_type,
        embedding_dim=embedding_dim,
        pretrained=False,
        num_classes=num_classes
    )
    model_with_clf.eval()

    with torch.no_grad():
        logits = model_with_clf(input_128)
        embeddings_from_clf = model_with_clf.get_embedding(input_128)

    print(f"   Logits shape: {logits.shape}")
    print(f"   Embeddings shape: {embeddings_from_clf.shape}")
    assert logits.shape == (1, num_classes), "Incorrect logits shape"
    assert embeddings_from_clf.shape == (1, embedding_dim), "Incorrect embeddings shape"
    print("   ✓ Classifier wrapper works correctly")

    print("\n" + "=" * 70)
    print("✓ All integration tests passed!")
    print("✓ ViT-Siamese is fully compatible with existing face recognition system")
    print("=" * 70)

    return True

if __name__ == "__main__":
    success = test_vit_integration()
    exit(0 if success else 1)