"""
System Setup Script
Configure the face recognition system with your trained model
"""

import json
import os
import sys
from pathlib import Path


def find_latest_model():
    """Find the most recently trained model"""
    experiments_dir = Path("experiments_metric")

    if not experiments_dir.exists():
        return None

    model_dirs = list(experiments_dir.glob("*/models/best_model.pth"))

    if not model_dirs:
        return None

    # Get most recent
    latest = max(model_dirs, key=lambda p: p.stat().st_mtime)
    return str(latest)


def find_latest_database():
    """Find the most recently created database"""
    experiments_dir = Path("experiments_metric")

    if not experiments_dir.exists():
        return None

    db_files = list(experiments_dir.glob("*/face_database.pkl"))

    if not db_files:
        return None

    # Get most recent
    latest = max(db_files, key=lambda p: p.stat().st_mtime)
    return str(latest)


def setup_api_config():
    """Interactive setup for API configuration"""

    print("\n" + "=" * 70)
    print("FACE RECOGNITION SYSTEM - SETUP")
    print("=" * 70 + "\n")

    # Find models
    print("Searching for trained models...")
    latest_model = find_latest_model()
    latest_db = find_latest_database()

    if latest_model:
        print(f"✓ Found model: {latest_model}")
    else:
        print("✗ No trained model found in experiments_metric/")

    if latest_db:
        print(f"✓ Found database: {latest_db}")
    else:
        print("✗ No face database found in experiments_metric/")

    print("\n" + "-" * 70 + "\n")

    # Get configuration
    print("Configuration:")
    print("")

    # Model path
    model_path = input(f"Model path [{latest_model or ''}]: ").strip()
    if not model_path and latest_model:
        model_path = latest_model

    if not os.path.exists(model_path):
        print(f"Error: Model file not found: {model_path}")
        sys.exit(1)

    # Database path
    db_path = input(f"Database path [{latest_db or ''}]: ").strip()
    if not db_path and latest_db:
        db_path = latest_db

    if not os.path.exists(db_path):
        print(f"Error: Database file not found: {db_path}")
        sys.exit(1)

    # Model type
    model_type = input("Model type [resnet50]: ").strip() or "resnet50"

    # Embedding dimension
    embedding_dim_str = input("Embedding dimension [512]: ").strip()
    embedding_dim = int(embedding_dim_str) if embedding_dim_str else 512

    # Detection threshold
    threshold_str = input("Detection threshold (0-1) [0.5]: ").strip()
    threshold = float(threshold_str) if threshold_str else 0.5

    # Confidence threshold for alerts
    conf_threshold_str = input("Alert confidence threshold (0-1) [0.3]: ").strip()
    conf_threshold = float(conf_threshold_str) if conf_threshold_str else 0.3

    # Top K matches
    top_k_str = input("Number of top matches to show [3]: ").strip()
    top_k = int(top_k_str) if top_k_str else 3

    # Create config
    config = {
        "model_path": model_path,
        "database_path": db_path,
        "model_type": model_type,
        "embedding_dim": embedding_dim,
        "threshold": threshold,
        "confidence_threshold": conf_threshold,
        "top_k": top_k
    }

    # Save config
    with open("api_config.json", 'w') as f:
        json.dump(config, f, indent=2)

    print("\n" + "=" * 70)
    print("✓ Configuration saved to api_config.json")
    print("=" * 70 + "\n")

    print("Configuration:")
    print(json.dumps(config, indent=2))

    print("\n" + "=" * 70)
    print("SETUP COMPLETE!")
    print("=" * 70 + "\n")

    print("Next steps:")
    print("  1. Start the system: ./start_system.sh")
    print("  2. Or manually:")
    print("     - Start API: python api_server.py")
    print("     - Start UI: streamlit run streamlit_app.py")
    print("")


if __name__ == "__main__":
    try:
        setup_api_config()
    except KeyboardInterrupt:
        print("\n\nSetup cancelled.")
        sys.exit(0)
    except Exception as e:
        print(f"\nError: {e}")
        sys.exit(1)