"""
Metric Learning Training Module
Training face recognition models with triplet loss, ArcFace, etc.
"""

import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

from embedding_model import create_embedding_model, count_parameters
from metric_learning_losses import (TripletLoss, OnlineTripletLoss, ArcFaceLoss,
                                     CosineFaceLoss, CenterLoss)
from triplet_sampler import PKSampler, batch_hard_triplet_loss


class MetricLearningTrainer:
    """Trainer for metric learning based face recognition"""

    def __init__(self, model, device, save_dir='./models_metric'):
        """
        Args:
            model: Embedding model
            device: Device to train on
            save_dir: Directory to save checkpoints
        """
        self.model = model.to(device)
        self.device = device
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'learning_rates': []
        }

    def train_epoch(self, train_loader, criterion, optimizer, loss_type='triplet'):
        """Train for one epoch"""
        self.model.train()
        running_loss = 0.0
        num_batches = 0

        pbar = tqdm(train_loader, desc='Training')
        for images, labels in pbar:
            images, labels = images.to(self.device), labels.to(self.device)

            optimizer.zero_grad()

            # Get embeddings
            if hasattr(self.model, 'get_embedding'):
                embeddings = self.model.get_embedding(images)
            else:
                embeddings = self.model(images)

            # Compute loss based on type
            if loss_type == 'arcface' or loss_type == 'cosineface':
                loss = criterion(embeddings, labels)
            elif loss_type == 'triplet_online':
                loss = criterion(embeddings, labels)
            elif loss_type == 'triplet_hard':
                loss = batch_hard_triplet_loss(embeddings, labels, margin=0.2)
            else:
                raise ValueError(f"Unknown loss type: {loss_type}")

            # Backward pass
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            num_batches += 1

            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        epoch_loss = running_loss / num_batches
        return epoch_loss

    def validate(self, val_loader, criterion, loss_type='triplet'):
        """Validate the model"""
        self.model.eval()
        running_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc='Validation'):
                images, labels = images.to(self.device), labels.to(self.device)

                # Get embeddings
                if hasattr(self.model, 'get_embedding'):
                    embeddings = self.model.get_embedding(images)
                else:
                    embeddings = self.model(images)

                # Compute loss
                if loss_type == 'arcface' or loss_type == 'cosineface':
                    loss = criterion(embeddings, labels)
                elif loss_type == 'triplet_online':
                    loss = criterion(embeddings, labels)
                elif loss_type == 'triplet_hard':
                    loss = batch_hard_triplet_loss(embeddings, labels, margin=0.2)
                else:
                    raise ValueError(f"Unknown loss type: {loss_type}")

                running_loss += loss.item()
                num_batches += 1

        epoch_loss = running_loss / num_batches
        return epoch_loss

    def train(self, train_loader, val_loader, num_epochs=50, learning_rate=0.001,
              loss_type='arcface', optimizer_type='adam', scheduler_type='reduce_on_plateau',
              weight_decay=1e-4, early_stopping_patience=10, **loss_kwargs):
        """
        Complete training loop

        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            num_epochs: Number of epochs
            learning_rate: Initial learning rate
            loss_type: Type of loss ('triplet_online', 'triplet_hard', 'arcface', 'cosineface')
            optimizer_type: Type of optimizer
            scheduler_type: Type of scheduler
            weight_decay: L2 regularization
            early_stopping_patience: Patience for early stopping
            **loss_kwargs: Additional arguments for loss function
        """
        # Create loss function
        if loss_type == 'triplet_online':
            criterion = OnlineTripletLoss(
                margin=loss_kwargs.get('margin', 0.2),
                triplet_selector=loss_kwargs.get('triplet_selector', 'hard')
            )
        elif loss_type == 'triplet_hard':
            criterion = None  # Use batch_hard_triplet_loss directly
        elif loss_type == 'arcface':
            # Get embedding dimension from model
            if hasattr(self.model, 'embedding_net'):
                embedding_dim = self.model.embedding_net.embedding_dim
            else:
                embedding_dim = self.model.embedding_dim

            # Get number of classes from train_loader
            if hasattr(train_loader.dataset, 'get_num_classes'):
                num_classes = train_loader.dataset.get_num_classes()
            else:
                num_classes = len(set(train_loader.dataset.labels))

            criterion = ArcFaceLoss(
                embedding_dim=embedding_dim,
                num_classes=num_classes,
                scale=loss_kwargs.get('scale', 30.0),
                margin=loss_kwargs.get('margin', 0.50)
            ).to(self.device)
        elif loss_type == 'cosineface':
            if hasattr(self.model, 'embedding_net'):
                embedding_dim = self.model.embedding_net.embedding_dim
            else:
                embedding_dim = self.model.embedding_dim

            if hasattr(train_loader.dataset, 'get_num_classes'):
                num_classes = train_loader.dataset.get_num_classes()
            else:
                num_classes = len(set(train_loader.dataset.labels))

            criterion = CosineFaceLoss(
                embedding_dim=embedding_dim,
                num_classes=num_classes,
                scale=loss_kwargs.get('scale', 30.0),
                margin=loss_kwargs.get('margin', 0.35)
            ).to(self.device)
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")

        # Optimizer
        if loss_type in ['arcface', 'cosineface']:
            # Need to optimize both model and loss parameters
            params = list(self.model.parameters()) + list(criterion.parameters())
        else:
            params = self.model.parameters()

        if optimizer_type == 'adam':
            optimizer = optim.Adam(params, lr=learning_rate, weight_decay=weight_decay)
        elif optimizer_type == 'sgd':
            optimizer = optim.SGD(params, lr=learning_rate, momentum=0.9,
                                 weight_decay=weight_decay)
        elif optimizer_type == 'adamw':
            optimizer = optim.AdamW(params, lr=learning_rate, weight_decay=weight_decay)
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_type}")

        # Scheduler
        if scheduler_type == 'reduce_on_plateau':
            scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
        elif scheduler_type == 'cosine':
            scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-6)
        else:
            scheduler = None

        # Training loop
        best_val_loss = float('inf')
        epochs_without_improvement = 0
        best_model_path = os.path.join(self.save_dir, 'best_model.pth')

        print(f"\nStarting metric learning training for {num_epochs} epochs...")
        print(f"Loss type: {loss_type}")
        print(f"Optimizer: {optimizer_type}, Scheduler: {scheduler_type}")
        print(f"Device: {self.device}\n")

        for epoch in range(num_epochs):
            start_time = time.time()

            # Train
            train_loss = self.train_epoch(train_loader, criterion, optimizer, loss_type)

            # Validate
            val_loss = self.validate(val_loader, criterion, loss_type)

            # Update learning rate
            current_lr = optimizer.param_groups[0]['lr']
            if scheduler:
                if scheduler_type == 'reduce_on_plateau':
                    scheduler.step(val_loss)
                else:
                    scheduler.step()

            # Save history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['learning_rates'].append(current_lr)

            # Print epoch summary
            epoch_time = time.time() - start_time
            print(f"\nEpoch [{epoch+1}/{num_epochs}] - Time: {epoch_time:.2f}s")
            print(f"Train Loss: {train_loss:.4f}")
            print(f"Val Loss: {val_loss:.4f}")
            print(f"Learning Rate: {current_lr:.6f}")

            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                epochs_without_improvement = 0

                save_dict = {
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_loss': val_loss,
                    'loss_type': loss_type,
                }

                if loss_type in ['arcface', 'cosineface']:
                    save_dict['criterion_state_dict'] = criterion.state_dict()

                torch.save(save_dict, best_model_path)
                print(f"*** New best model saved with val_loss: {val_loss:.4f} ***")
            else:
                epochs_without_improvement += 1

            # Early stopping
            if epochs_without_improvement >= early_stopping_patience:
                print(f"\nEarly stopping triggered after {epoch+1} epochs")
                print(f"Best validation loss: {best_val_loss:.4f}")
                break

            print("-" * 70)

        # Save final model
        final_model_path = os.path.join(self.save_dir, 'final_model.pth')
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'history': self.history,
            'loss_type': loss_type,
        }, final_model_path)

        print(f"\nTraining complete!")
        print(f"Best validation loss: {best_val_loss:.4f}")
        print(f"Best model saved to: {best_model_path}")
        print(f"Final model saved to: {final_model_path}")

        return self.history

    def plot_training_history(self, save_path='./results/metric_learning_history.png'):
        """Plot training history"""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        fig, axes = plt.subplots(1, 2, figsize=(15, 5))

        # Loss
        axes[0].plot(self.history['train_loss'], label='Train Loss')
        axes[0].plot(self.history['val_loss'], label='Val Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Metric Learning Loss')
        axes[0].legend()
        axes[0].grid(True)

        # Learning rate
        axes[1].plot(self.history['learning_rates'])
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Learning Rate')
        axes[1].set_title('Learning Rate Schedule')
        axes[1].set_yscale('log')
        axes[1].grid(True)

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"Training history plot saved to: {save_path}")


if __name__ == "__main__":
    from face_dataset import create_data_loaders

    print("Testing metric learning trainer...")

    device = torch.device(torch.accelerator.current_accelerator() if torch.accelerator.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load data
    data_dir = "./data/chokepoint/facerecognition"
    loaders = create_data_loaders(data_dir, batch_size=32, num_workers=2)

    # Create embedding model
    model = create_embedding_model('resnet18', embedding_dim=512,
                                  pretrained=False, num_classes=None)

    print(f"Model parameters: {count_parameters(model):,}")

    # Create trainer
    trainer = MetricLearningTrainer(model, device)

    # Test training with ArcFace
    print("\nTesting ArcFace training for 2 epochs...")
    trainer.train(loaders['train'], loaders['val'], num_epochs=2,
                 loss_type='arcface', learning_rate=0.001)