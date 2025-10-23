"""
Main Script for Metric Learning Face Recognition
Supports triplet loss, ArcFace, and other metric learning approaches
"""

import argparse
import os
import torch
import json
from datetime import datetime

from face_dataset import create_data_loaders
from embedding_model import create_embedding_model, count_parameters
from train import MetricLearningTrainer
from face_database import FaceDatabase


def main(args):
    """Main function for metric learning face recognition"""

    # Set random seeds
    # torch.manual_seed(args.seed)
    # if torch.cuda.is_available():
    #     torch.cuda.manual_seed(args.seed)

    # Setup device
    device = torch.device(torch.accelerator.current_accelerator() if torch.accelerator.is_available() else 'cpu')

    print("\n" + "=" * 70)
    print("METRIC LEARNING FACE RECOGNITION SYSTEM")
    print("=" * 70)
    print(f"Device: {device}")
    print(f"Model: {args.model_type}")
    print(f"Loss: {args.loss_type}")
    print(f"Embedding dimension: {args.embedding_dim}")
    print("=" * 70 + "\n")

    # Create data loaders
    if args.train or args.build_database:
        print("Loading dataset...")
        loaders = create_data_loaders(
            root_dir=args.data_dir,
            batch_size=args.batch_size,
            image_size=args.image_size,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            num_workers=args.num_workers
        )

        num_classes = loaders['num_classes']
        print(f"\nNumber of classes: {num_classes}")

    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(args.output_dir, f"{args.model_type}_{args.loss_type}_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)

    model_dir = os.path.join(output_dir, 'models')
    results_dir = os.path.join(output_dir, 'results')
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    # Training
    if args.train:
        print("\n" + "=" * 70)
        print("TRAINING")
        print("=" * 70)

        # Create model
        print(f"\nCreating {args.model_type} embedding model...")
        model = create_embedding_model(
            model_type=args.model_type,
            embedding_dim=args.embedding_dim,
            pretrained=args.pretrained,
            num_classes=None  # Pure embedding model
        )

        num_params = count_parameters(model)
        print(f"Total trainable parameters: {num_params:,}")

        # Save configuration
        config = {
            'model_type': args.model_type,
            'embedding_dim': args.embedding_dim,
            'num_classes': num_classes,
            'batch_size': args.batch_size,
            'image_size': args.image_size,
            'learning_rate': args.lr,
            'num_epochs': args.epochs,
            'loss_type': args.loss_type,
            'optimizer': args.optimizer,
            'scheduler': args.scheduler,
            'pretrained': args.pretrained,
            'weight_decay': args.weight_decay,
            'device': str(device),
            'num_parameters': num_params,
            'timestamp': timestamp
        }

        with open(os.path.join(output_dir, 'config.json'), 'w') as f:
            json.dump(config, f, indent=4)

        # Create trainer
        trainer = MetricLearningTrainer(model, device, save_dir=model_dir)

        # Train
        loss_kwargs = {}
        if args.loss_type in ['triplet_online', 'triplet_hard']:
            loss_kwargs['margin'] = args.margin
        if args.loss_type == 'triplet_online':
            loss_kwargs['triplet_selector'] = args.triplet_selector
        if args.loss_type in ['arcface', 'cosineface']:
            loss_kwargs['scale'] = args.scale
            loss_kwargs['margin'] = args.margin

        history = trainer.train(
            train_loader=loaders['train'],
            val_loader=loaders['val'],
            num_epochs=args.epochs,
            learning_rate=args.lr,
            loss_type=args.loss_type,
            optimizer_type=args.optimizer,
            scheduler_type=args.scheduler,
            weight_decay=args.weight_decay,
            early_stopping_patience=args.patience,
            **loss_kwargs
        )

        # Plot training history
        trainer.plot_training_history(
            save_path=os.path.join(results_dir, 'training_history.png')
        )

        # Save history
        with open(os.path.join(results_dir, 'training_history.json'), 'w') as f:
            json.dump(history, f, indent=4)

        print(f"\nTraining complete! Results saved to: {output_dir}")

    # Build face database
    if args.build_database:
        print("\n" + "=" * 70)
        print("BUILDING FACE DATABASE")
        print("=" * 70)

        # Determine model path
        if args.checkpoint:
            model_path = args.checkpoint
        elif args.train:
            model_path = os.path.join(model_dir, 'best_model.pth')
        else:
            raise ValueError("Need either --checkpoint or --train to build database")

        # Create database
        db = FaceDatabase(
            model_path=model_path,
            model_type=args.model_type,
            embedding_dim=args.embedding_dim,
            device=device
        )

        # Build from dataset
        db.build_from_dataset(args.data_dir)

        # Save database
        db_path = os.path.join(output_dir, 'face_database.pkl')
        db.save(db_path)

        # Export summary
        summary_path = os.path.join(output_dir, 'database_summary.json')
        db.export_summary(summary_path)

        # Visualize embeddings
        if args.visualize:
            print("\nVisualizing embeddings...")
            db.visualize_embeddings(
                method='tsne',
                save_path=os.path.join(results_dir, 'embeddings_tsne.png')
            )
            db.visualize_embeddings(
                method='pca',
                save_path=os.path.join(results_dir, 'embeddings_pca.png')
            )

        print(f"\nDatabase complete! Saved to: {db_path}")

    print("\n" + "=" * 70)
    print("ALL OPERATIONS COMPLETED")
    print(f"Output directory: {output_dir}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Metric Learning Face Recognition System')

    # Data arguments
    parser.add_argument('--data_dir', type=str,
                       default='./data/chokepoint/facerecognition',
                       help='Path to dataset directory')
    parser.add_argument('--output_dir', type=str, default='./experiments_metric',
                       help='Directory to save outputs')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for training')
    parser.add_argument('--image_size', type=int, default=128,
                       help='Image size for resizing')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of data loading workers')
    parser.add_argument('--train_ratio', type=float, default=0.7,
                       help='Proportion of data for training')
    parser.add_argument('--val_ratio', type=float, default=0.15,
                       help='Proportion of data for validation')
    parser.add_argument('--test_ratio', type=float, default=0.15,
                       help='Proportion of data for testing')

    # Model arguments
    parser.add_argument('--model_type', type=str, default='resnet50',
                       choices=['custom_cnn', 'resnet18', 'resnet34', 'resnet50', 'resnet101',
                               'mobilenet', 'vit_tiny', 'vit_small', 'vit_base', 'vit_large'],
                       help='Type of model architecture')
    parser.add_argument('--embedding_dim', type=int, default=512,
                       help='Dimension of face embeddings')
    parser.add_argument('--pretrained', action='store_true',
                       help='Use pretrained weights')
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='Path to model checkpoint')

    # Training arguments
    parser.add_argument('--train', action='store_true',
                       help='Train the model')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--optimizer', type=str, default='adam',
                       choices=['adam', 'sgd', 'adamw'],
                       help='Optimizer type')
    parser.add_argument('--scheduler', type=str, default='reduce_on_plateau',
                       choices=['reduce_on_plateau', 'cosine', 'none'],
                       help='Learning rate scheduler')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                       help='Weight decay (L2 regularization)')
    parser.add_argument('--patience', type=int, default=10,
                       help='Early stopping patience')

    # Loss arguments
    parser.add_argument('--loss_type', type=str, default='arcface',
                       choices=['triplet_online', 'triplet_hard', 'arcface', 'cosineface'],
                       help='Type of metric learning loss')
    parser.add_argument('--margin', type=float, default=0.2,
                       help='Margin for triplet loss or ArcFace')
    parser.add_argument('--scale', type=float, default=30.0,
                       help='Scale parameter for ArcFace/CosineFace')
    parser.add_argument('--triplet_selector', type=str, default='hard',
                       choices=['hard', 'semi-hard', 'all'],
                       help='Triplet selection strategy')

    # Database arguments
    parser.add_argument('--build_database', action='store_true',
                       help='Build face database after training')
    parser.add_argument('--visualize', action='store_true',
                       help='Visualize embeddings')


    args = parser.parse_args()

    main(args)