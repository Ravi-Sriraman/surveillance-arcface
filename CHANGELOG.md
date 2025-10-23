# Changelog

## Version 2.0.0 (Current) - Metric Learning Only

### Major Changes
- **Removed classification-based system** - Streamlined to metric learning only
- **Renamed files**:
  - `main_metric_learning.py` → `main.py`
  - `train_metric_learning.py` → `train.py`
  - `README_METRIC_LEARNING.md` → `README.md`
- **Cleaned up project** - Removed 12 classification-specific files

### Current System (Metric Learning)
- **Core Files** (11 total):
  - `main.py` - Training and database building
  - `train.py` - Metric learning trainer
  - `face_dataset.py` - Dataset loading
  - `embedding_model.py` - Embedding networks
  - `metric_learning_losses.py` - ArcFace, Triplet, CosineFace
  - `triplet_sampler.py` - Batch sampling
  - `face_verification.py` - 1:1 verification & 1:N identification
  - `face_database.py` - Database management
  - `README.md` - Complete guide
  - `PROJECT_SUMMARY.md` - Quick overview
  - `requirements.txt` - Dependencies

### Features
- **Face Verification** (1:1 matching)
- **Face Identification** (1:N matching)
- **Unknown Detection** with threshold
- **Dynamic Database** - Add people without retraining
- **Multiple Loss Functions**: ArcFace, CosineFace, Triplet (hard/online)
- **Multiple Architectures**: ResNet (18/34/50/101), MobileNet, Custom CNN
- **Embedding Visualization**: t-SNE and PCA
- **Production Ready**: ROC curves, threshold calibration, batch processing

### Why Metric Learning Only?
- ✅ More flexible (add people anytime)
- ✅ Face verification support
- ✅ Unknown detection
- ✅ Scalable to unlimited people
- ✅ Modern approach used in production systems

## Version 1.0.1

### Fixed
- Removed deprecated `verbose=True` parameter from `ReduceLROnPlateau`
- Fixed PyTorch compatibility

## Version 1.0.0 (Deprecated - Had Both Systems)

### Original Features (Removed)
- Classification-based system for fixed 29 people
- Both classification and metric learning approaches
- Multiple comparison documents

### Reason for Removal
- Confusion having two systems
- Metric learning is more powerful and flexible
- Simplified maintenance and documentation