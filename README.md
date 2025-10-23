### Face Recognition with Metric Learning - Complete Guide

## 🆕 NEW: Web Application with Live Camera!

**Real-time face recognition with browser-based UI:**
```bash
# Quick start (3 steps)
1. python setup_system.py      # Configure
2. ./start_system.sh            # Start web app
3. Open http://localhost:8501   # Access UI
```

- ✅ Live camera feed in browser
- ✅ Real-time face recognition
- ✅ Instant alerts when faces detected
- ✅ Web-based database management
- ✅ REST API for integration

**📖 Full guide:** See [WEB_APP_GUIDE.md](WEB_APP_GUIDE.md)

---

## What is Metric Learning?

**Metric Learning** trains neural networks to learn a similarity metric in an embedding space where:
- Similar faces (same person) are close together
- Different faces (different people) are far apart

This is different from classification which only recognizes a fixed set of people.

## Key Advantages over Classification

| Feature | Classification | Metric Learning |
|---------|---------------|-----------------|
| Add new person | Requires retraining | Just add to database |
| Unknown detection | No | Yes (via threshold) |
| Scalability | Poor (model size grows) | Excellent |
| Face verification | Not designed for it | Native support |
| Database size | Fixed (29 people) | Unlimited |

## System Components

### 1. Loss Functions (`metric_learning_losses.py`)

#### **Triplet Loss**
- Learns: distance(anchor, positive) < distance(anchor, negative) + margin
- Best for: General face recognition
- Variants: Online triplet mining (hard, semi-hard, all)

#### **ArcFace Loss** (Recommended)
- State-of-the-art for face recognition
- Adds angular margin in hypersphere
- Best accuracy in practice

#### **CosineFace Loss**
- Similar to ArcFace but with cosine margin
- Slightly faster than ArcFace

### 2. Embedding Models (`embedding_model.py`)

All models output L2-normalized embeddings:
- `FaceEmbeddingCNN`: Custom CNN (512-d embeddings)
- `ResNetEmbedding`: ResNet18/34/50/101
- `MobileNetEmbedding`: Lightweight for mobile
- `ViTSiameseEmbedding`: **NEW!** Vision Transformer (ViT) - Best accuracy
  - `vit_tiny`: 6M params, fast inference
  - `vit_small`: 23M params, balanced (recommended)
  - `vit_base`: 86M params, high accuracy
  - `vit_large`: 307M params, best accuracy

📖 **For ViT usage guide, see [VIT_SIAMESE_GUIDE.md](VIT_SIAMESE_GUIDE.md)**

### 3. Training (`train_metric_learning.py`)

Specialized trainer for metric learning with:
- Multiple loss function support
- Embedding visualization
- Checkpoint management

### 4. Face Verification (`face_verification.py`)

**1:1 Matching**: "Is this person the same as that person?"
- `FaceVerifier.verify(img1, img2)` → True/False
- Automatic threshold calibration
- ROC curve analysis

### 5. Face Identification (`face_verification.py`)

**1:N Matching**: "Who is this person?"
- `FaceIdentifier.identify(query_img)` → Top-K matches
- Unknown person detection
- Dynamic database (add people anytime)

### 6. Face Database (`face_database.py`)

- Store embeddings for all known people
- Fast similarity search
- Embedding visualization (t-SNE, PCA)
- Import/export functionality

## Quick Start

### 1. Train with ArcFace (Best Accuracy)

```bash
python main_metric_learning.py \
    --train \
    --loss_type arcface \
    --model_type resnet50 \
    --pretrained \
    --embedding_dim 512 \
    --epochs 30 \
    --lr 0.0001 \
    --build_database \
    --visualize
```

### 2. Train with Triplet Loss

```bash
python main_metric_learning.py \
    --train \
    --loss_type triplet_hard \
    --model_type resnet18 \
    --embedding_dim 512 \
    --margin 0.2 \
    --epochs 50
```

### 3. Train with ViT-Siamese (Best Accuracy) 🆕

```bash
python main.py \
    --train \
    --loss_type arcface \
    --model_type vit_small \
    --pretrained \
    --embedding_dim 512 \
    --epochs 30 \
    --lr 0.0001 \
    --build_database \
    --visualize
```

### 4. Build Face Database Only

```bash
python main.py \
    --build_database \
    --checkpoint ./experiments_metric/resnet50_arcface_20231022/models/best_model.pth \
    --model_type resnet50 \
    --embedding_dim 512 \
    --visualize
```

## Usage Examples

### Face Verification (1:1)

```python
from face_verification import FaceVerifier

# Load verifier
verifier = FaceVerifier(
    model_path='./experiments_metric/best_model.pth',
    model_type='resnet50',
    embedding_dim=512
)

# Calibrate threshold on validation set
from face_dataset import create_data_loaders
loaders = create_data_loaders('./data/chokepoint/facerecognition')
threshold, roc_data = verifier.calibrate_threshold(loaders['val'], target_far=0.01)

# Verify two faces
result = verifier.verify('person1_img1.jpg', 'person1_img2.jpg')
print(f"Same person: {result['verified']}")
print(f"Distance: {result['distance']:.4f}")
print(f"Threshold: {result['threshold']:.4f}")

# Different people
result = verifier.verify('person1_img1.jpg', 'person2_img1.jpg')
print(f"Same person: {result['verified']}")  # False
```

### Face Identification (1:N)

```python
from face_verification import FaceIdentifier

# Create identifier
identifier = FaceIdentifier(
    model_path='./experiments_metric/best_model.pth',
    model_type='resnet50',
    embedding_dim=512
)

# Add people to database
identifier.add_person(
    person_id='john',
    image_paths=['john_1.jpg', 'john_2.jpg', 'john_3.jpg'],
    person_name='John Doe'
)

identifier.add_person(
    person_id='jane',
    image_paths=['jane_1.jpg', 'jane_2.jpg'],
    person_name='Jane Smith'
)

# Save database
identifier.save_database('./my_face_database.pkl')

# Identify person in query image
matches = identifier.identify('query.jpg', top_k=5, threshold=0.6)

for person_id, distance, person_name in matches:
    print(f"{person_name}: {distance:.4f}")

# Output:
# John Doe: 0.2341
# Jane Smith: 0.8956
# ...
```

### Building Large Database

```python
from face_database import FaceDatabase

# Load model and build database
db = FaceDatabase(
    model_path='./experiments_metric/best_model.pth',
    model_type='resnet50',
    embedding_dim=512
)

# Build from directory structure
db.build_from_dataset('./data/chokepoint/facerecognition')

# Get statistics
stats = db.get_statistics()
print(f"Database has {stats['num_persons']} persons")
print(f"Total images: {stats['total_images']}")

# Search for matches
results = db.identify_image('query.jpg', top_k=5, threshold=0.5)
for person_id, distance, metadata in results:
    print(f"{person_id}: {distance:.4f}")

# Visualize embeddings
db.visualize_embeddings(method='tsne', save_path='./embeddings.png')

# Save for later use
db.save('./face_database.pkl')
```

### Add New Person (No Retraining!)

```python
from face_database import FaceDatabase

# Load existing database
db = FaceDatabase(
    model_path='./experiments_metric/best_model.pth',
    model_type='resnet50'
)
db.load('./face_database.pkl')

# Add new person instantly
db.add_person(
    person_id='person_new',
    image_paths=['new_person_1.jpg', 'new_person_2.jpg'],
    metadata={'name': 'New Employee', 'department': 'Engineering'}
)

# Save updated database
db.save('./face_database.pkl')

# That's it! No retraining needed!
```

## Command Line Arguments

### Data Arguments
- `--data_dir`: Dataset directory
- `--batch_size`: Batch size (default: 32)
- `--image_size`: Image size (default: 128)
- `--train_ratio/val_ratio/test_ratio`: Data split ratios

### Model Arguments
- `--model_type`: Model architecture (resnet50, resnet18, custom_cnn, mobilenet)
- `--embedding_dim`: Embedding dimension (default: 512)
- `--pretrained`: Use ImageNet pretrained weights

### Training Arguments
- `--train`: Enable training
- `--epochs`: Number of epochs (default: 50)
- `--lr`: Learning rate (default: 0.001)
- `--optimizer`: Optimizer type (adam, sgd, adamw)

### Loss Arguments
- `--loss_type`: Loss function
  - `arcface`: ArcFace loss (best accuracy)
  - `cosineface`: CosineFace loss
  - `triplet_hard`: Hard triplet mining
  - `triplet_online`: Online triplet loss
- `--margin`: Margin parameter (0.2 for triplet, 0.5 for ArcFace)
- `--scale`: Scale parameter for ArcFace (default: 30.0)

### Database Arguments
- `--build_database`: Build face database
- `--visualize`: Create embedding visualizations

## Loss Function Comparison

### ArcFace (Recommended)
```bash
python main_metric_learning.py --train --loss_type arcface --margin 0.5 --scale 30.0
```
- **Pros**: Best accuracy, state-of-the-art
- **Cons**: Slightly slower training
- **Use when**: You want maximum accuracy

### Triplet Loss (Hard Mining)
```bash
python main_metric_learning.py --train --loss_type triplet_hard --margin 0.2
```
- **Pros**: Fast, interpretable
- **Cons**: Requires careful margin tuning
- **Use when**: You want simple, fast training

### CosineFace
```bash
python main_metric_learning.py --train --loss_type cosineface --margin 0.35 --scale 30.0
```
- **Pros**: Good accuracy, faster than ArcFace
- **Cons**: Slightly lower accuracy than ArcFace
- **Use when**: Speed vs accuracy tradeoff

## Model Architecture Comparison

| Model | Parameters | Speed | Accuracy | Embedding Size |
|-------|-----------|-------|----------|----------------|
| MobileNet | ~3M | Very Fast | Good | 512 |
| ResNet18 | ~11M | Fast | Very Good | 512 |
| ResNet50 | ~24M | Medium | Excellent | 512 |
| Custom CNN | ~25M | Medium | Good | 512 |
| **ViT-Tiny** 🆕 | **~6M** | **Fast** | **Very Good** | **512** |
| **ViT-Small** 🆕 | **~23M** | **Medium** | **Excellent** | **512** |
| **ViT-Base** 🆕 | **~86M** | **Slow** | **Outstanding** | **512** |
| **ViT-Large** 🆕 | **~307M** | **Very Slow** | **Best** | **512** |

## Performance Tips

### For Best Accuracy
```bash
python main_metric_learning.py \
    --train \
    --model_type resnet50 \
    --pretrained \
    --loss_type arcface \
    --embedding_dim 512 \
    --margin 0.5 \
    --scale 30.0 \
    --lr 0.0001 \
    --epochs 50 \
    --image_size 224
```

### For Fast Training
```bash
python main_metric_learning.py \
    --train \
    --model_type mobilenet \
    --loss_type triplet_hard \
    --embedding_dim 256 \
    --lr 0.001 \
    --epochs 30 \
    --batch_size 64
```

### For Mobile Deployment
```bash
python main_metric_learning.py \
    --train \
    --model_type mobilenet \
    --loss_type arcface \
    --embedding_dim 256 \
    --pretrained \
    --epochs 30
```

## Output Structure

```
experiments_metric/{model}_{loss}_{timestamp}/
├── config.json                    # Training configuration
├── models/
│   ├── best_model.pth            # Best checkpoint
│   └── final_model.pth           # Final checkpoint
├── results/
│   ├── training_history.png      # Loss curves
│   ├── embeddings_tsne.png       # t-SNE visualization
│   └── embeddings_pca.png        # PCA visualization
├── face_database.pkl             # Face database
└── database_summary.json         # Database stats
```

## Evaluation Metrics

### Verification Metrics
- **TAR (True Accept Rate)**: % of genuine pairs correctly verified
- **FAR (False Accept Rate)**: % of impostor pairs incorrectly verified
- **ROC Curve**: TAR vs FAR tradeoff
- **EER (Equal Error Rate)**: Point where FAR = FRR

### Identification Metrics
- **Top-1 Accuracy**: % correct at rank 1
- **Top-5 Accuracy**: % correct in top-5
- **mAP (mean Average Precision)**

## Troubleshooting

### "Loss not decreasing"
- Reduce learning rate (try 0.0001 or 0.00001)
- Increase margin (for triplet loss)
- Check batch size (too small = unstable)

### "Out of memory"
- Reduce batch size
- Reduce embedding dimension
- Use smaller model (mobilenet)
- Reduce image size

### "Embeddings not separating well"
- Train longer (more epochs)
- Use ArcFace instead of triplet loss
- Increase embedding dimension (512 → 1024)
- Use pretrained weights

## Comparison: Classification vs Metric Learning

### When to Use Classification
- ✓ Fixed set of people (your 29 persons)
- ✓ Won't add new people
- ✓ Simple deployment
- ✓ Fastest inference

### When to Use Metric Learning
- ✓ Need to add people dynamically
- ✓ Need face verification
- ✓ Need "unknown" detection
- ✓ Large or growing database
- ✓ Face search/retrieval

## Advanced Usage

### Custom Distance Metrics
```python
def custom_distance(emb1, emb2):
    # Weighted Euclidean
    weights = np.array([1.0] * 256 + [2.0] * 256)  # Weight different dimensions
    diff = (emb1 - emb2) * weights
    return np.linalg.norm(diff)
```

### Multi-Model Ensemble
```python
# Combine predictions from multiple models
models = [model1, model2, model3]
embeddings = []

for model in models:
    emb = model.get_embedding(image)
    embeddings.append(emb)

# Average embeddings
final_embedding = np.mean(embeddings, axis=0)
```

### Online Learning
After deploying, you can keep adding people without any downtime or retraining.

## Next Steps

1. **Train your first embedding model**: Use ArcFace with ResNet50
2. **Build face database**: From your dataset
3. **Test verification**: Compare same/different person pairs
4. **Test identification**: Query faces against database
5. **Deploy**: Add new people as needed!

## References

- ArcFace: https://arxiv.org/abs/1801.07698
- Triplet Loss: https://arxiv.org/abs/1503.03832
- CosineFace: https://arxiv.org/abs/1801.09414

## Support

For issues or questions:
1. Check this guide
2. See example usage in each module's `__main__` section
3. Review training logs