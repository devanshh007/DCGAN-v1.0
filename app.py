"""
DCGAN MNIST Generator - Streamlit Web App

An interactive web application for generating MNIST-style handwritten digits
using a pre-trained Deep Convolutional Generative Adversarial Network (DCGAN).

Features:
- Generate single or multiple digits
- Adjust generation parameters
- Download generated images
- View model architecture and training information

Author: Your Name
Date: 2025
"""

import streamlit as st
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import io
import zipfile
import os
from dcgan_model import DCGAN


# Page configuration
st.set_page_config(
    page_title="DCGAN MNIST Generator",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #2e8b57;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_dcgan_model(model_path):
    """
    Load the pre-trained DCGAN model
    
    Args:
        model_path (str): Path to the generator model
        
    Returns:
        DCGAN: Loaded DCGAN instance
    """
    try:
        dcgan = DCGAN()
        dcgan.load_model(model_path)
        return dcgan
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None


def generate_digit_grid(dcgan, num_images, seed=None):
    """
    Generate a grid of digits
    
    Args:
        dcgan: DCGAN model instance
        num_images (int): Number of images to generate
        seed (int): Random seed for reproducibility
        
    Returns:
        PIL.Image: Generated digit grid
    """
    # Calculate grid dimensions
    grid_size = int(np.ceil(np.sqrt(num_images)))
    
    # Generate images
    if seed is not None:
        tf.random.set_seed(seed)
    
    noise = tf.random.normal([num_images, dcgan.latent_dim])
    generated_images = dcgan.generator(noise, training=False)
    
    # Convert to numpy and normalize to [0, 255]
    images = ((generated_images * 127.5 + 127.5)).numpy().astype(np.uint8)
    
    # Create grid
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(8, 8))
    fig.patch.set_facecolor('white')
    
    for i in range(grid_size * grid_size):
        row = i // grid_size
        col = i % grid_size
        
        if grid_size == 1:
            ax = axes
        elif grid_size == 2:
            ax = axes[row] if len(axes.shape) == 1 else axes[row, col]
        else:
            ax = axes[row, col]
        
        if i < num_images:
            ax.imshow(images[i, :, :, 0], cmap='gray')
        else:
            ax.axis('off')
        
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect('equal')
    
    plt.tight_layout()
    plt.subplots_adjust(wspace=0.1, hspace=0.1)
    
    # Convert to PIL Image
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    buf.seek(0)
    pil_image = Image.open(buf)
    plt.close()
    
    return pil_image, images


def create_download_zip(images):
    """
    Create a ZIP file containing individual digit images
    
    Args:
        images: Generated images array
        
    Returns:
        bytes: ZIP file content
    """
    zip_buffer = io.BytesIO()
    
    with zipfile.ZipFile(zip_buffer, 'w') as zip_file:
        for i, img in enumerate(images):
            img_buffer = io.BytesIO()
            pil_img = Image.fromarray(img[:, :, 0], mode='L')
            pil_img.save(img_buffer, format='PNG')
            zip_file.writestr(f'generated_digit_{i+1:03d}.png', img_buffer.getvalue())
    
    return zip_buffer.getvalue()


def main():
    """Main Streamlit application"""
    
    # Header
    st.markdown('<div class="main-header">🎨 DCGAN MNIST Generator</div>', unsafe_allow_html=True)
    st.markdown("""
    <div style="text-align: center; margin-bottom: 2rem;">
        Generate realistic handwritten digits using a Deep Convolutional Generative Adversarial Network (DCGAN)
        trained on the MNIST dataset.
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar configuration
    st.sidebar.markdown("## 🎛️ Generation Settings")
    
    # Model loading
    model_path = st.sidebar.text_input(
        "Generator Model Path",
        value="./models/generator.keras",
        help="Path to the pre-trained generator model"
    )
    
    # Check if model exists
    if not os.path.exists(model_path):
        st.sidebar.error("❌ Model file not found!")
        st.error(f"""
        **Model not found!** 
        
        Please ensure you have:
        1. Trained the model using `python train.py`
        2. Placed the generator model at: `{model_path}`
        
        Or update the model path in the sidebar.
        """)
        return
    
    # Load model
    with st.spinner("Loading DCGAN model..."):
        dcgan = load_dcgan_model(model_path)
    
    if dcgan is None:
        return
    
    st.sidebar.success("✅ Model loaded successfully!")
    
    # Generation parameters
    st.sidebar.markdown("### Parameters")
    
    num_images = st.sidebar.slider(
        "Number of digits to generate",
        min_value=1,
        max_value=25,
        value=9,
        help="Choose how many digits to generate (1-25)"
    )
    
    use_seed = st.sidebar.checkbox(
        "Use fixed seed for reproducibility",
        value=False,
        help="Enable for consistent results across generations"
    )
    
    seed_value = None
    if use_seed:
        seed_value = st.sidebar.number_input(
            "Random seed",
            min_value=0,
            max_value=9999,
            value=42,
            help="Set seed value for reproducible results"
        )
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown('<div class="sub-header">Generated Digits</div>', unsafe_allow_html=True)
        
        # Generate button
        if st.button("🎲 Generate New Digits", type="primary", use_container_width=True):
            with st.spinner("Generating digits..."):
                grid_image, individual_images = generate_digit_grid(dcgan, num_images, seed_value)
                
                # Store in session state
                st.session_state.generated_grid = grid_image
                st.session_state.generated_images = individual_images
        
        # Display generated images
        if 'generated_grid' in st.session_state:
            st.image(
                st.session_state.generated_grid,
                caption=f"Generated {num_images} MNIST-style digits",
                use_column_width=True
            )
            
            # Download options
            st.markdown("### 📥 Download Options")
            
            col_download1, col_download2 = st.columns(2)
            
            with col_download1:
                # Download grid image
                img_buffer = io.BytesIO()
                st.session_state.generated_grid.save(img_buffer, format='PNG')
                st.download_button(
                    label="📄 Download Grid Image",
                    data=img_buffer.getvalue(),
                    file_name=f"dcgan_digits_grid_{num_images}.png",
                    mime="image/png",
                    use_container_width=True
                )
            
            with col_download2:
                # Download individual images as ZIP
                if len(st.session_state.generated_images) > 1:
                    zip_data = create_download_zip(st.session_state.generated_images)
                    st.download_button(
                        label="📦 Download All Images (ZIP)",
                        data=zip_data,
                        file_name=f"dcgan_digits_{num_images}_images.zip",
                        mime="application/zip",
                        use_container_width=True
                    )
        else:
            st.info("👆 Click 'Generate New Digits' to create your first batch of handwritten digits!")
    
    with col2:
        st.markdown('<div class="sub-header">Model Information</div>', unsafe_allow_html=True)
        
        # Model stats
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Architecture", "DCGAN")
        st.metric("Dataset", "MNIST")
        st.metric("Image Size", "28×28")
        st.metric("Latent Dimension", "100")
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Model architecture details
        with st.expander("🏗️ Model Architecture"):
            st.markdown("""
            **Generator:**
            - Dense layer (100 → 7×7×256)
            - Reshape to 7×7×256
            - Conv2DTranspose (7×7×128)
            - Conv2DTranspose (14×14×64)  
            - Conv2DTranspose (28×28×1)
            
            **Discriminator:**
            - Conv2D (28×28 → 14×14×64)
            - Conv2D (14×14 → 7×7×128)
            - Flatten and Dense (1 output)
            """)
        
        # Training information
        with st.expander("📊 Training Details"):
            st.markdown("""
            **Training Configuration:**
            - Optimizer: Adam (1e-4 learning rate)
            - Loss: Binary Crossentropy
            - Batch Size: 256
            - Training Data: 60,000 MNIST images
            
            **DCGAN Features:**
            - No fully connected layers (except first generator layer)
            - BatchNormalization in generator
            - LeakyReLU activations
            - Tanh activation for generator output
            """)
        
        # Usage tips
        with st.expander("💡 Usage Tips"):
            st.markdown("""
            **For best results:**
            - Try different numbers of digits (1-25)
            - Use fixed seeds to reproduce favorite generations
            - Generate multiple batches to see variety
            - Download individual images for further use
            
            **Quality varies:** Each generation produces unique results
            with different levels of quality and clarity.
            """)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; margin-top: 2rem;">
        🤖 Built with TensorFlow & Streamlit | 
        <a href="https://github.com/your-username/DCGAN-v1" target="_blank">View on GitHub</a>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
