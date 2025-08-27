# DCGAN MNIST Digit Generator 🎨

A production-ready Deep Convolutional Generative Adversarial Network (DCGAN) implementation for generating MNIST-style handwritten digits, complete with training scripts and an interactive Streamlit web application.

![DCGAN Generated Digits](https://img.shields.io/badge/DCGAN-MNIST%20Generator-blue?style=for-the-badge&logo=tensorflow)

## ✨ Features

- **🏗️ Clean Architecture**: Modular DCGAN implementation following best practices
- **🚀 Easy Training**: Simple script to train your own model on MNIST
- **🎨 Interactive Web App**: Streamlit-based UI for generating digits
- **📊 Training Visualization**: Real-time loss curves and generated samples
- **📥 Export Options**: Download individual images or complete grids
- **🔄 Reproducible Results**: Seed control for consistent generations

## 🖼️ Sample Results

### Training Progress Animation
![DCGAN Training Progress](dcgan-training.gif)

*DCGAN learning to generate MNIST digits over training epochs*

### Generated Samples
*Add your final generated digit samples here after training*

## 🛠️ Installation

### Prerequisites
- Python 3.8+
- CUDA-compatible GPU (recommended)

### Setup
```bash
# Clone the repository
git clone https://github.com/your-username/DCGAN-v1.git
cd DCGAN-v1

# Install dependencies
pip install -r requirements.txt
```

## 🚀 Quick Start

### 1. Train the Model
```bash
# Train DCGAN on MNIST dataset
python train.py --epochs 50 --batch_size 256

# Advanced training with custom parameters
python train.py --epochs 100 --batch_size 128 --save_interval 5
```

**Training Options:**
- `--epochs`: Number of training epochs (default: 50)
- `--batch_size`: Batch size for training (default: 256)
- `--save_interval`: Save generated images every N epochs (default: 10)
- `--checkpoint_dir`: Directory to save model checkpoints (default: ./checkpoints)

### 2. Run the Web Application
```bash
# Launch Streamlit app
streamlit run app.py
```

Then open your browser and navigate to `http://localhost:8501`

### 3. Use Pre-trained Models
If you have pre-trained models (e.g., from Google Colab training), place them in the `models/` directory:
```
models/
├── generator.keras      # Pre-trained generator
└── discriminator.keras  # Pre-trained discriminator
```

## 📁 Project Structure

```
DCGAN-v1/
├── 📄 dcgan_model.py      # DCGAN model implementation
├── 🚀 train.py           # Training script
├── 🎨 app.py             # Streamlit web application
├── 📋 requirements.txt   # Python dependencies
├── 📖 README.md          # This file
├── 📊 models/            # Saved models directory
├── 🖼️ generated_images/  # Training progress images
└── 💾 checkpoints/       # Model checkpoints
```

## 🏗️ Model Architecture

### Generator
- **Input**: 100-dimensional noise vector
- **Architecture**: Dense → Reshape → 3x Conv2DTranspose layers
- **Output**: 28×28 grayscale image
- **Activation**: Tanh (output range: [-1, 1])

### Discriminator  
- **Input**: 28×28 grayscale image
- **Architecture**: 2x Conv2D layers → Flatten → Dense
- **Output**: Single probability score
- **Features**: Dropout and LeakyReLU for stability

## 📊 Training Process

The training process includes:

1. **Data Loading**: Automatic MNIST dataset download and preprocessing
2. **Model Initialization**: Generator and discriminator setup
3. **Adversarial Training**: Alternating generator/discriminator optimization
4. **Progress Monitoring**: Loss curves and sample generation
5. **Model Saving**: Automatic checkpoint and final model export

### Training Outputs
- `training_history.png` - Loss curves and training metrics
- `dcgan_training.gif` - Animated training progress
- `final_generated_samples.png` - Final quality samples
- Model checkpoints in `checkpoints/` directory

## 🎨 Web Application Features

### Interactive Generation
- Generate 1-25 digits at once
- Seed control for reproducible results
- Real-time generation with progress indicators

### Download Options
- Individual images as PNG
- Complete grid as single image  
- Bulk download as ZIP archive

### Model Information
- Architecture details and training info
- Usage tips and best practices
- Performance metrics display

## 🔧 Advanced Usage

### Custom Training on Google Colab
For faster training with GPU acceleration:

```python
# In Google Colab notebook
!git clone https://github.com/your-username/DCGAN-v1.git
%cd DCGAN-v1
!pip install -r requirements.txt

# Train with GPU acceleration
!python train.py --epochs 100 --batch_size 512

# Save trained models to Google Drive
from google.colab import drive
drive.mount('/content/drive')

# Copy trained models
!cp checkpoints/final_generator.keras /content/drive/MyDrive/
!cp checkpoints/final_discriminator.keras /content/drive/MyDrive/
```

### Programmatic Usage
```python
from dcgan_model import DCGAN

# Load pre-trained model
dcgan = DCGAN()
dcgan.load_model('models/generator.keras')

# Generate images
images = dcgan.generate_images(num_images=10, seed=42)

# Save individual images
for i, img in enumerate(images):
    plt.imsave(f'digit_{i}.png', img[:,:,0], cmap='gray')
```

## 📈 Performance Tips

### Training Optimization
- Use batch size 256-512 for optimal GPU utilization
- Monitor discriminator accuracy (should stay around 70-80%)
- Early stopping if generator/discriminator losses diverge significantly

### Generation Quality
- Higher epoch counts generally improve quality
- Experiment with different random seeds
- Multiple generations show model variety

## 🤝 Contributing

Contributions are welcome! Here are some ways to help:

- 🐛 Report bugs and issues
- 💡 Suggest new features or improvements
- 📚 Improve documentation
- 🔧 Submit pull requests

### Development Setup
```bash
# Fork and clone the repository
git clone https://github.com/your-username/DCGAN-v1.git

# Create development environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install in development mode
pip install -e .
```

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Original DCGAN Paper**: [Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks](https://arxiv.org/abs/1511.06434)
- **TensorFlow Team**: For the excellent deep learning framework
- **Streamlit**: For making web app development simple and intuitive
- **MNIST Dataset**: Classic handwritten digit dataset

## 📚 References

- [DCGAN Paper (Radford et al., 2015)](https://arxiv.org/abs/1511.06434)
- [TensorFlow DCGAN Tutorial](https://www.tensorflow.org/tutorials/generative/dcgan)
- [GAN Training Tips](https://github.com/soumith/ganhacks)

---

<div align="center">

**⭐ Star this repository if you found it helpful!**

Made with ❤️ using TensorFlow and Streamlit

</div>
