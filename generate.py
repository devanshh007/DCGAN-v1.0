"""
DCGAN Model Inference Script

This script allows you to generate images using a pre-trained DCGAN model
without the Streamlit interface. Useful for batch generation or integration
into other applications.

Usage:
    python generate.py --model_path models/generator.keras --num_images 25 --output_dir outputs/

Author: Your Name
Date: 2025
"""

import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from dcgan_model import DCGAN


def save_individual_images(images, output_dir, prefix="generated"):
    """
    Save individual generated images
    
    Args:
        images: Generated images array
        output_dir (str): Output directory
        prefix (str): Filename prefix
    """
    os.makedirs(output_dir, exist_ok=True)
    
    for i, img in enumerate(images):
        filename = f"{prefix}_{i+1:03d}.png"
        filepath = os.path.join(output_dir, filename)
        
        # Convert to PIL and save
        pil_img = Image.fromarray(img[:, :, 0], mode='L')
        pil_img.save(filepath)
    
    print(f"✅ Saved {len(images)} individual images to {output_dir}")


def save_grid_image(images, output_path, grid_size=None):
    """
    Save images as a grid
    
    Args:
        images: Generated images array
        output_path (str): Output file path
        grid_size (int): Grid size (auto-calculated if None)
    """
    num_images = len(images)
    
    if grid_size is None:
        grid_size = int(np.ceil(np.sqrt(num_images)))
    
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(10, 10))
    fig.patch.set_facecolor('white')
    
    for i in range(grid_size * grid_size):
        row = i // grid_size
        col = i % grid_size
        
        if grid_size == 1:
            ax = axes
        else:
            ax = axes[row, col] if grid_size > 1 else axes[i]
        
        if i < num_images:
            ax.imshow(images[i, :, :, 0], cmap='gray')
        
        ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✅ Saved grid image to {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Generate images using pre-trained DCGAN')
    parser.add_argument('--model_path', type=str, default='models/generator.keras',
                        help='Path to the generator model')
    parser.add_argument('--num_images', type=int, default=25,
                        help='Number of images to generate')
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed for reproducible generation')
    parser.add_argument('--output_dir', type=str, default='outputs',
                        help='Output directory for generated images')
    parser.add_argument('--save_individual', action='store_true',
                        help='Save individual images in addition to grid')
    parser.add_argument('--grid_size', type=int, default=None,
                        help='Grid size for the output image (auto if not specified)')
    
    args = parser.parse_args()
    
    # Validate inputs
    if not os.path.exists(args.model_path):
        print(f"❌ Model file not found: {args.model_path}")
        return
    
    if args.num_images <= 0:
        print("❌ Number of images must be positive")
        return
    
    print("🎨 DCGAN Image Generation")
    print(f"📁 Model: {args.model_path}")
    print(f"🖼️  Images: {args.num_images}")
    print(f"🎲 Seed: {args.seed if args.seed else 'Random'}")
    print(f"📂 Output: {args.output_dir}")
    print()
    
    # Initialize DCGAN
    print("🏗️  Loading DCGAN model...")
    dcgan = DCGAN()
    dcgan.load_model(args.model_path)
    
    # Generate images
    print("🎨 Generating images...")
    images = dcgan.generate_images(num_images=args.num_images, seed=args.seed)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Save grid image
    grid_path = os.path.join(args.output_dir, f"generated_grid_{args.num_images}.png")
    save_grid_image(images, grid_path, args.grid_size)
    
    # Save individual images if requested
    if args.save_individual:
        individual_dir = os.path.join(args.output_dir, "individual")
        save_individual_images(images, individual_dir)
    
    print(f"\n🎉 Generation complete!")
    print(f"📁 Files saved to: {args.output_dir}")
    
    if args.save_individual:
        print(f"   • Grid: generated_grid_{args.num_images}.png")
        print(f"   • Individual: individual/ directory")
    else:
        print(f"   • Grid: generated_grid_{args.num_images}.png")
        print("\n💡 Use --save_individual to also save individual images")


if __name__ == "__main__":
    main()
