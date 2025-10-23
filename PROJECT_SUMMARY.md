# Face Recognition System - Metric Learning Approach

## 🎯 Project Overview

A production-ready face recognition system using **metric learning** with PyTorch. This system learns face embeddings that enable:
- **Face Verification** (1:1): "Are these the same person?"
- **Face Identification** (1:N): "Who is this person?"
- **Unknown Detection**: Identify people not in the database
- **Dynamic Database**: Add new people without retraining

## 📁 Project Structure (11 Files)

### Core System
1. **main.py** - Main training and database building pipeline
2. **train.py** - Metric learning trainer
3. **face_dataset.py** - Dataset loading and preprocessing
4. **embedding_model.py** - Embedding network architectures
5. **metric_learning_losses.py** - ArcFace, Triplet Loss, CosineFace
6. **triplet_sampler.py** - Batch sampling and triplet mining
7. **face_verification.py** - 1:1 verification and 1:N identification
8. **face_database.py** - Face database management

### Documentation & Config
9. **README.md** - Complete usage guide
10. **CHANGELOG.md** - Version history
11. **requirements.txt** - Dependencies

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train with ArcFace (Recommended)
```bash
python main.py \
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

### 3. Use the Trained System

**Face Verification (1:1 Matching):**
```python
from face_verification import FaceVerifier

verifier = FaceVerifier('experiments_metric/.../models/best_model.pth')
result = verifier.verify('person1_img1.jpg', 'person1_img2.jpg')
print(f"Same person: {result['verified']}")
```

**Face Identification (1:N Matching):**
```python
from face_verification import FaceIdentifier

identifier = FaceIdentifier('experiments_metric/.../models/best_model.pth')
identifier.load_database('experiments_metric/.../face_database.pkl')

matches = identifier.identify('query.jpg', top_k=5)
for person_id, distance, name in matches:
    print(f"{name}: distance={distance:.4f}")
```

**Add New Person (No Retraining!):**
```python
from face_database import FaceDatabase

db = FaceDatabase('experiments_metric/.../models/best_model.pth')
db.load('face_database.pkl')

# Add new person instantly
db.add_person(
    person_id='new_person',
    image_paths=['new_1.jpg', 'new_2.jpg'],
    metadata={'name': 'John Doe'}
)

db.save('face_database.pkl')
```

## 🎓 Key Features

### 1. State-of-the-Art Loss Functions
- **ArcFace**: Best accuracy, angular margin loss
- **CosineFace**: Good accuracy, cosine margin
- **Triplet Loss**: Hard/semi-hard/all triplet mining
- **Online Triplet**: Efficient within-batch mining

### 2. Multiple Architectures
- **ResNet** (18/34/50/101): Best accuracy
- **MobileNet**: Lightweight for mobile
- **Custom CNN**: Flexible architecture

### 3. Complete Pipeline
- Data augmentation
- Learning rate scheduling
- Early stopping
- Model checkpointing
- Embedding visualization (t-SNE, PCA)

### 4. Production Features
- Dynamic face database
- Threshold calibration
- ROC curve analysis
- Batch processing
- Unknown detection

## 📊 Model Comparison

| Model | Parameters | Speed | Accuracy | Use Case |
|-------|-----------|-------|----------|----------|
| **ResNet50** | ~24M | Medium | Excellent (96-99%) | Best accuracy |
| **ResNet18** | ~11M | Fast | Very Good (92-96%) | Balanced |
| **MobileNet** | ~3M | Very Fast | Good (88-94%) | Mobile/Edge |
| **Custom CNN** | ~25M | Medium | Good (85-92%) | Flexibility |

## 🔬 Loss Function Comparison

| Loss | Accuracy | Training Speed | Use When |
|------|----------|----------------|----------|
| **ArcFace** | ⭐⭐⭐⭐⭐ Best | Medium | Maximum accuracy needed |
| **CosineFace** | ⭐⭐⭐⭐ Very Good | Fast | Good accuracy, faster training |
| **Triplet (Hard)** | ⭐⭐⭐ Good | Fast | Simple, interpretable |
| **Triplet (Online)** | ⭐⭐⭐⭐ Very Good | Medium | Balanced approach |

## 💡 Usage Examples

### Example 1: Train Best Model
```bash
python main.py \
    --train \
    --loss_type arcface \
    --model_type resnet50 \
    --pretrained \
    --epochs 50 \
    --batch_size 32 \
    --lr 0.0001 \
    --margin 0.5 \
    --scale 30.0 \
    --build_database \
    --visualize
```

### Example 2: Fast Training
```bash
python main.py \
    --train \
    --loss_type triplet_hard \
    --model_type mobilenet \
    --embedding_dim 256 \
    --epochs 20 \
    --batch_size 64
```

### Example 3: Build Database Only
```bash
python main.py \
    --build_database \
    --checkpoint path/to/best_model.pth \
    --model_type resnet50 \
    --visualize
```

## 📈 Expected Performance

### Dataset: 63,570 images, 29 persons

| Configuration | Verification Acc | Training Time | Inference Speed |
|--------------|------------------|---------------|-----------------|
| **ArcFace + ResNet50** | 96-99% | ~3 hours | 20ms/image (GPU) |
| **ArcFace + ResNet18** | 93-96% | ~2 hours | 12ms/image (GPU) |
| **Triplet + MobileNet** | 88-93% | ~1.5 hours | 8ms/image (GPU) |

## 🗂️ Output Structure

```
experiments_metric/{model}_{loss}_{timestamp}/
├── config.json                    # Training configuration
├── models/
│   ├── best_model.pth            # Best checkpoint
│   └── final_model.pth           # Final checkpoint
├── results/
│   ├── training_history.png      # Loss curves
│   ├── training_history.json     # Metrics
│   ├── embeddings_tsne.png       # t-SNE visualization
│   └── embeddings_pca.png        # PCA visualization
├── face_database.pkl             # Face embeddings database
└── database_summary.json         # Database statistics
```

## 🎯 Use Cases

### ✅ Perfect For:
1. **Access Control** - Growing employee/member database
2. **Photo Organization** - Search and cluster faces
3. **Security Systems** - Verification with unknown detection
4. **Attendance Systems** - Scalable to many people
5. **Social Apps** - Face tagging and search

### ⚠️ Not Ideal For:
1. Fixed small group that never changes (classification might be simpler)
2. Real-time video (would need optimization)
3. Very low-resolution images (<32x32)

## 🔧 Command Line Arguments

### Essential Arguments
```bash
--train                    # Enable training mode
--loss_type arcface       # Loss function (arcface, triplet_hard, etc.)
--model_type resnet50     # Model architecture
--pretrained              # Use ImageNet weights
--build_database          # Build face database
--visualize               # Create embedding visualizations
```

### Training Parameters
```bash
--epochs 50               # Number of training epochs
--batch_size 32           # Batch size
--lr 0.001                # Learning rate
--embedding_dim 512       # Embedding dimension
--margin 0.5              # Loss margin (ArcFace)
--scale 30.0              # Loss scale (ArcFace)
```

### Data Parameters
```bash
--data_dir ./data/chokepoint/facerecognition
--train_ratio 0.7         # Training split
--val_ratio 0.15          # Validation split
--test_ratio 0.15         # Test split
```

## 🚨 Troubleshooting

### Out of Memory
```bash
# Reduce batch size
--batch_size 16

# Use smaller model
--model_type resnet18

# Reduce embedding dimension
--embedding_dim 256
```

### Poor Accuracy
```bash
# Use pretrained weights
--pretrained

# Train longer
--epochs 100

# Use ArcFace loss
--loss_type arcface
```

### Slow Training
```bash
# Use smaller model
--model_type mobilenet

# Reduce image size
--image_size 64

# Use triplet loss
--loss_type triplet_hard
```

## 📚 Documentation

- **README.md**: Complete usage guide with examples
- **CHANGELOG.md**: Version history and updates
- **Code Comments**: Comprehensive docstrings in all modules

## 🔬 Technical Details

### Embedding Space
- **Dimension**: 512 (configurable: 128-2048)
- **Normalization**: L2-normalized to unit sphere
- **Distance Metric**: Cosine similarity or Euclidean

### Data Augmentation
- Random horizontal flip (p=0.5)
- Random rotation (±10°)
- Color jitter (brightness ±20%, contrast ±20%)

### Training Strategy
- Learning rate scheduling (ReduceLROnPlateau or Cosine)
- Early stopping (patience=10)
- Gradient clipping (if needed)
- Mixed precision training (optional)

## 🎓 Key Concepts

### Metric Learning
Learn a distance metric where similar faces are close together and different faces are far apart.

### ArcFace Loss
Adds angular margin in the hypersphere space for better class separation.

### Triplet Loss
Ensures distance(anchor, positive) + margin < distance(anchor, negative).

### Face Verification
1:1 matching - determine if two images are the same person.

### Face Identification
1:N matching - find the best match in a database.

## 🌟 Advantages Over Classification

| Feature | This System | Classification |
|---------|-------------|----------------|
| Add new person | ✅ Instant | ❌ Retrain needed |
| Unknown detection | ✅ Yes | ❌ No |
| Database size | ✅ Unlimited | ❌ Fixed |
| Verification | ✅ Native | ❌ Not designed |
| Scalability | ✅ Excellent | ❌ Poor |

## 📦 Dependencies

- PyTorch >= 1.9.0
- torchvision >= 0.10.0
- numpy >= 1.19.0
- scikit-learn >= 0.24.0
- matplotlib >= 3.3.0
- PIL >= 8.0.0
- tqdm >= 4.60.0

## 📄 License

This implementation is for educational and research purposes.

## 🙏 Acknowledgments

- **ArcFace**: Deng et al., "ArcFace: Additive Angular Margin Loss for Deep Face Recognition"
- **Triplet Loss**: Schroff et al., "FaceNet: A Unified Embedding for Face Recognition and Clustering"
- **Dataset**: ChokePoint Dataset

## 📞 Support

For questions or issues:
1. Check README.md for detailed usage
2. Review code comments and docstrings
3. Refer to example scripts in `__main__` sections

---

**Ready to build your face recognition system!** 🚀