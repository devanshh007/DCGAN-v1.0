import tensorflow as tf
from tensorflow.keras import layers
import numpy as np
import os
import matplotlib.pyplot as plt
from tqdm import tqdm
import time
import glob

# Optional import for GIF creation
try:
    import imageio
    IMAGEIO_AVAILABLE = True
except ImportError:
    IMAGEIO_AVAILABLE = False


class DCGAN:
    def __init__(self, img_rows=28, img_cols=28, channels=1, latent_dim=100):
        """
        Deep Convolutional Generative Adversarial Network for MNIST digit generation
        
        Args:
            img_rows (int): Image height (default: 28 for MNIST)
            img_cols (int): Image width (default: 28 for MNIST)
            channels (int): Number of image channels (default: 1 for grayscale)
            latent_dim (int): Dimension of noise vector input (default: 100)
        """
        self.img_rows = img_rows
        self.img_cols = img_cols
        self.channels = channels
        self.img_shape = (img_rows, img_cols, channels)
        self.latent_dim = latent_dim
        
        # Build models
        self.generator = self._build_generator()
        self.discriminator = self._build_discriminator()
        
        # Define optimizers
        self.generator_optimizer = tf.keras.optimizers.Adam(1e-4)
        self.discriminator_optimizer = tf.keras.optimizers.Adam(1e-4)
        
        # Define loss function
        self.cross_entropy = tf.keras.losses.BinaryCrossentropy(from_logits=True)
        
    def _build_generator(self):
        """
        Build the Generator model
        
        The generator takes a noise vector and generates a 28x28 grayscale image.
        Architecture follows DCGAN paper guidelines with transpose convolutions.
        
        Returns:
            tf.keras.Model: Generator model
        """
        model = tf.keras.Sequential([
            # Transform noise into 7x7x256 feature map
            layers.Dense(7*7*256, use_bias=False, input_shape=(self.latent_dim,)),
            layers.BatchNormalization(),
            layers.LeakyReLU(),
            layers.Reshape((7, 7, 256)),
            
            # Upsample to 7x7x128 (no size change)
            layers.Conv2DTranspose(128, (5, 5), strides=(1, 1), padding='same', use_bias=False),
            layers.BatchNormalization(),
            layers.LeakyReLU(),
            
            # Upsample to 14x14x64
            layers.Conv2DTranspose(64, (5, 5), strides=(2, 2), padding='same', use_bias=False),
            layers.BatchNormalization(),
            layers.LeakyReLU(),
            
            # Upsample to 28x28x1 (final output)
            layers.Conv2DTranspose(1, (5, 5), strides=(2, 2), padding='same', 
                                 use_bias=False, activation='tanh')
        ], name="Generator")
        
        return model
    
    def _build_discriminator(self):
        """
        Build the Discriminator model
        
        The discriminator takes a 28x28 grayscale image and outputs a single value
        indicating whether the image is real (1) or fake (0).
        
        Returns:
            tf.keras.Model: Discriminator model
        """
        model = tf.keras.Sequential([
            # Downsample to 14x14x64
            layers.Conv2D(64, (5, 5), strides=(2, 2), padding='same',
                         input_shape=self.img_shape),
            layers.LeakyReLU(),
            layers.Dropout(0.3),
            
            # Downsample to 7x7x128
            layers.Conv2D(128, (5, 5), strides=(2, 2), padding='same'),
            layers.LeakyReLU(),
            layers.Dropout(0.3),
            
            # Flatten and classify
            layers.Flatten(),
            layers.Dense(1)  # No activation (logits for BCE loss)
        ], name="Discriminator")
        
        return model
    
    def discriminator_loss(self, real_output, fake_output):
        """Calculate discriminator loss"""
        real_loss = self.cross_entropy(tf.ones_like(real_output), real_output)
        fake_loss = self.cross_entropy(tf.zeros_like(fake_output), fake_output)
        total_loss = real_loss + fake_loss
        return total_loss
    
    def generator_loss(self, fake_output):
        """Calculate generator loss"""
        return self.cross_entropy(tf.ones_like(fake_output), fake_output)
    
    @tf.function
    def train_step(self, images):
        """
        Perform one training step for both generator and discriminator
        
        Args:
            images: Batch of real images
            
        Returns:
            tuple: (generator_loss, discriminator_loss)
        """
        batch_size = tf.shape(images)[0]
        noise = tf.random.normal([batch_size, self.latent_dim])
        
        with tf.GradientTape() as gen_tape, tf.GradientTape() as disc_tape:
            # Generate fake images
            generated_images = self.generator(noise, training=True)
            
            # Get discriminator outputs
            real_output = self.discriminator(images, training=True)
            fake_output = self.discriminator(generated_images, training=True)
            
            # Calculate losses
            gen_loss = self.generator_loss(fake_output)
            disc_loss = self.discriminator_loss(real_output, fake_output)
        
        # Calculate gradients
        gradients_of_generator = gen_tape.gradient(gen_loss, self.generator.trainable_variables)
        gradients_of_discriminator = disc_tape.gradient(disc_loss, self.discriminator.trainable_variables)
        
        # Apply gradients
        self.generator_optimizer.apply_gradients(
            zip(gradients_of_generator, self.generator.trainable_variables))
        self.discriminator_optimizer.apply_gradients(
            zip(gradients_of_discriminator, self.discriminator.trainable_variables))
        
        return gen_loss, disc_loss
    
    def generate_images(self, num_images=16, seed=None):
        """
        Generate images using the trained generator
        
        Args:
            num_images (int): Number of images to generate
            seed (int): Random seed for reproducible results
            
        Returns:
            numpy.ndarray: Generated images (normalized to 0-255 range)
        """
        if seed is not None:
            tf.random.set_seed(seed)
            
        noise = tf.random.normal([num_images, self.latent_dim])
        generated_images = self.generator(noise, training=False)
        
        # Convert from [-1, 1] to [0, 255]
        generated_images = (generated_images * 127.5 + 127.5).numpy().astype(np.uint8)
        return generated_images
    
    def save_generated_images(self, images, epoch, save_dir="generated_images"):
        """
        Save a grid of generated images
        
        Args:
            images: Generated images array
            epoch (int): Current epoch number
            save_dir (str): Directory to save images
        """
        os.makedirs(save_dir, exist_ok=True)
        
        fig = plt.figure(figsize=(4, 4))
        for i in range(min(16, images.shape[0])):  # Show up to 16 images
            plt.subplot(4, 4, i+1)
            plt.imshow(images[i, :, :, 0], cmap='gray')
            plt.axis('off')
        
        plt.tight_layout()
        plt.savefig(f'{save_dir}/image_at_epoch_{epoch:04d}.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    def create_gif(self, image_dir="generated_images", gif_name="dcgan_training.gif"):
        """
        Create an animated GIF from training images
        
        Args:
            image_dir (str): Directory containing training images
            gif_name (str): Output GIF filename
        """
        if not IMAGEIO_AVAILABLE:
            print("⚠️  imageio not available. Skipping GIF creation.")
            print("   Install with: pip install imageio")
            return
            
        filenames = glob.glob(f'{image_dir}/image_at_epoch_*.png')
        filenames = sorted(filenames)
        
        if not filenames:
            print("No training images found to create GIF")
            return
            
        try:
            with imageio.get_writer(gif_name, mode='I') as writer:
                for filename in filenames:
                    image = imageio.imread(filename)
                    writer.append_data(image)
                # Add final image twice for pause effect
                if filenames:
                    image = imageio.imread(filenames[-1])
                    writer.append_data(image)
            
            print(f"✅ GIF saved as {gif_name}")
        except Exception as e:
            print(f"❌ Error creating GIF: {e}")
            print("   Make sure imageio is installed: pip install imageio")

    def train(self, dataset, epochs, save_interval=10, checkpoint_dir='./checkpoints'):
        """
        Train the DCGAN model
        
        Args:
            dataset: TensorFlow dataset containing training images
            epochs (int): Number of training epochs
            save_interval (int): Save images every N epochs
            checkpoint_dir (str): Directory to save model checkpoints
            
        Returns:
            dict: Training history with losses
        """
        os.makedirs(checkpoint_dir, exist_ok=True)
        os.makedirs("generated_images", exist_ok=True)
        
        # Setup checkpoint
        checkpoint_prefix = os.path.join(checkpoint_dir, "ckpt")
        checkpoint = tf.train.Checkpoint(
            generator_optimizer=self.generator_optimizer,
            discriminator_optimizer=self.discriminator_optimizer,
            generator=self.generator,
            discriminator=self.discriminator
        )
        
        # Fixed seed for consistent image generation during training
        num_examples_to_generate = 16
        seed = tf.random.normal([num_examples_to_generate, self.latent_dim])
        
        # Training history
        history = {'gen_loss': [], 'disc_loss': []}
        
        print(f"🚀 Starting DCGAN training for {epochs} epochs...")
        
        for epoch in range(epochs):
            start = time.time()
            
            # Train for one epoch
            epoch_gen_loss = []
            epoch_disc_loss = []
            
            for image_batch in dataset:
                gen_loss, disc_loss = self.train_step(image_batch)
                epoch_gen_loss.append(gen_loss)
                epoch_disc_loss.append(disc_loss)
            
            # Calculate average losses
            avg_gen_loss = tf.reduce_mean(epoch_gen_loss)
            avg_disc_loss = tf.reduce_mean(epoch_disc_loss)
            
            history['gen_loss'].append(float(avg_gen_loss))
            history['disc_loss'].append(float(avg_disc_loss))
            
            # Generate and save images
            if epoch % save_interval == 0 or epoch == epochs - 1:
                generated_images = self.generator(seed, training=False)
                # Convert to uint8 for saving
                images_uint8 = ((generated_images * 127.5 + 127.5)).numpy().astype(np.uint8)
                self.save_generated_images(images_uint8, epoch)
            
            # Save checkpoint every 15 epochs
            if (epoch + 1) % 15 == 0:
                checkpoint.save(file_prefix=checkpoint_prefix)
            
            # Print progress
            if epoch % 10 == 0 or epoch == epochs - 1:
                print(f'⏰ Epoch {epoch+1}/{epochs}: '
                      f'Gen Loss: {avg_gen_loss:.4f}, '
                      f'Disc Loss: {avg_disc_loss:.4f}, '
                      f'Time: {time.time()-start:.2f}s')
        
        # Save final models
        self.generator.save(f'{checkpoint_dir}/final_generator.keras')
        self.discriminator.save(f'{checkpoint_dir}/final_discriminator.keras')
        
        # Create training GIF
        self.create_gif()
        
        print("✅ Training completed successfully!")
        print(f"📁 Models saved to: {checkpoint_dir}")
        print(f"📊 Final Generator Loss: {history['gen_loss'][-1]:.4f}")
        print(f"📊 Final Discriminator Loss: {history['disc_loss'][-1]:.4f}")
        
        return history
    
    def load_model(self, generator_path):
        """
        Load a pre-trained generator model
        
        Args:
            generator_path (str): Path to the saved generator model
        """
        try:
            self.generator = tf.keras.models.load_model(generator_path)
            print(f"✅ Generator loaded successfully from {generator_path}")
        except Exception as e:
            print(f"❌ Error loading generator: {e}")
            
    def save_model(self, save_dir="./models"):
        """
        Save the trained models
        
        Args:
            save_dir (str): Directory to save the models
        """
        os.makedirs(save_dir, exist_ok=True)
        
        generator_path = os.path.join(save_dir, "generator.keras")
        discriminator_path = os.path.join(save_dir, "discriminator.keras")
        
        self.generator.save(generator_path)
        self.discriminator.save(discriminator_path)
        
        print(f"✅ Models saved to {save_dir}")
        return generator_path, discriminator_path
