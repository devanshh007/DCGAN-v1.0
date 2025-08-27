# DCGAN Model Weights

This directory contains the trained DCGAN model weights.

## Files Structure

After training, this directory should contain:

```
models/
├── generator.keras        # Trained generator model
├── discriminator.keras    # Trained discriminator model (optional for inference)
└── README.md             # This file
```

## Usage

### For Training
Run the training script to generate these model files:
```bash
python train.py --epochs 50
```

### For Google Colab Training
If you trained the model on Google Colab:

1. Train the model using the training script
2. Download the generated models:
   - `final_generator.keras`
   - `final_discriminator.keras`
3. Place them in this `models/` directory
4. Rename `final_generator.keras` to `generator.keras` for the Streamlit app

### For Streamlit App
The web application expects to find:
- `models/generator.keras` - Main generator model for inference

## Model Information

- **Architecture**: DCGAN (Deep Convolutional GAN)
- **Dataset**: MNIST handwritten digits
- **Input**: 100-dimensional noise vector
- **Output**: 28×28 grayscale images
- **Training**: ~50-100 epochs recommended

## File Sizes (Approximate)
- Generator: ~6-8 MB
- Discriminator: ~2-3 MB

## Notes
- Only the generator is needed for image generation
- The discriminator is useful for continued training
- Models are saved in Keras format (.keras extension)
