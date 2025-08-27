"""
DCGAN Training Script for MNIST Digit Generation

This script trains a Deep Convolutional Generative Adversarial Network (DCGAN) 
on the MNIST dataset to generate handwritten digits.

Usage:
    python train.py

The script will:
1. Load and preprocess the MNIST dataset
2. Create and train the DCGAN model  
3. Save generated images during training
4. Save the final trained models
5. Create an animated GIF showing training progress

Author: Your Name
Date: 2025
"""

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from dcgan_model import DCGAN
import os
import argparse


def load_mnist_data():
    """
    Load and preprocess MNIST dataset
    
    Returns:
        numpy.ndarray: Preprocessed training images normalized to [-1, 1]
    """
    print("📥 Loading MNIST dataset...")
    (train_images, train_labels), (_, _) = tf.keras.datasets.mnist.load_data()
    
    # Reshape and normalize to [-1, 1] range (required for DCGAN)
    train_images = train_images.reshape(train_images.shape[0], 28, 28, 1).astype('float32')
    train_images = (train_images - 127.5) / 127.5
    
    print(f"✅ Loaded {train_images.shape[0]} training images")
    return train_images


def create_dataset(train_images, buffer_size=60000, batch_size=256):
    """
    Create TensorFlow dataset from images
    
    Args:
        train_images: Preprocessed training images
        buffer_size (int): Buffer size for shuffling
        batch_size (int): Batch size for training
        
    Returns:
        tf.data.Dataset: Batched and shuffled dataset
    """
    print(f"🔄 Creating dataset with batch size {batch_size}...")
    train_dataset = tf.data.Dataset.from_tensor_slices(train_images).shuffle(buffer_size).batch(batch_size)
    return train_dataset


def plot_training_history(history, save_path="training_history.png"):
    """
    Plot and save training loss curves
    
    Args:
        history (dict): Training history containing losses
        save_path (str): Path to save the plot
    """
    plt.figure(figsize=(12, 5))
    
    # Loss curves
    plt.subplot(1, 2, 1)
    plt.plot(history['gen_loss'], label='Generator Loss', color='blue', alpha=0.7)
    plt.plot(history['disc_loss'], label='Discriminator Loss', color='red', alpha=0.7)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('DCGAN Training Losses')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Loss difference (training balance indicator)
    plt.subplot(1, 2, 2)
    loss_diff = np.array(history['disc_loss']) - np.array(history['gen_loss'])
    plt.plot(loss_diff, label='Discriminator - Generator Loss', color='purple', alpha=0.7)
    plt.axhline(y=0, color='black', linestyle='--', alpha=0.5, label='Perfect Balance')
    plt.xlabel('Epoch')
    plt.ylabel('Loss Difference')
    plt.title('Training Balance (closer to 0 is better)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"📊 Training history saved to {save_path}")


def main():
    """Main training function"""
    parser = argparse.ArgumentParser(description='Train DCGAN on MNIST')
    parser.add_argument('--epochs', type=int, default=50, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=256, help='Batch size')
    parser.add_argument('--save_interval', type=int, default=10, help='Save images every N epochs')
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints', help='Checkpoint directory')
    
    args = parser.parse_args()
    
    # Configuration
    EPOCHS = args.epochs
    BATCH_SIZE = args.batch_size
    BUFFER_SIZE = 60000
    
    print("🎯 DCGAN Training Configuration:")
    print(f"   • Epochs: {EPOCHS}")
    print(f"   • Batch Size: {BATCH_SIZE}")
    print(f"   • Save Interval: {args.save_interval}")
    print(f"   • Checkpoint Dir: {args.checkpoint_dir}")
    print()
    
    # Load and prepare data
    train_images = load_mnist_data()
    train_dataset = create_dataset(train_images, BUFFER_SIZE, BATCH_SIZE)
    
    # Initialize DCGAN
    print("🏗️  Initializing DCGAN model...")
    dcgan = DCGAN()
    
    print("📋 Model Architecture:")
    print("Generator Summary:")
    dcgan.generator.summary()
    print("\nDiscriminator Summary:")
    dcgan.discriminator.summary()
    print()
    
    # Train the model
    history = dcgan.train(
        dataset=train_dataset,
        epochs=EPOCHS,
        save_interval=args.save_interval,
        checkpoint_dir=args.checkpoint_dir
    )
    
    # Plot training history
    plot_training_history(history)
    
    # Generate final samples
    print("\n🎨 Generating final sample images...")
    sample_images = dcgan.generate_images(num_images=25, seed=42)
    
    # Save sample grid
    plt.figure(figsize=(10, 10))
    for i in range(25):
        plt.subplot(5, 5, i+1)
        plt.imshow(sample_images[i, :, :, 0], cmap='gray')
        plt.axis('off')
    plt.suptitle('Final Generated MNIST Digits', fontsize=16, y=0.95)
    plt.tight_layout()
    plt.savefig('final_generated_samples.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("🎉 Training completed successfully!")
    print(f"📈 Final Generator Loss: {history['gen_loss'][-1]:.4f}")
    print(f"📈 Final Discriminator Loss: {history['disc_loss'][-1]:.4f}")
    print("\n📁 Generated Files:")
    print("   • final_generated_samples.png - Sample generated digits")
    print("   • training_history.png - Training loss curves")
    print("   • dcgan_training.gif - Training progress animation")
    print(f"   • {args.checkpoint_dir}/ - Saved models and checkpoints")


if __name__ == "__main__":
    # Enable mixed precision for faster training (optional)
    # tf.keras.mixed_precision.set_global_policy('mixed_float16')
    
    main()
