#!/bin/bash
# Training script for MambaVision flower classification

# Activate virtual environment
source .venv/bin/activate

# Create necessary directories
mkdir -p checkpoints logs eval_results

# Start training with default settings
echo "Starting training with MambaVision-T model..."
python train.py \
    --model mamba_vision_T \
    --batch-size 64 \
    --epochs 100 \
    --lr 5e-5

echo "Training completed!"
echo "To evaluate the model, run:"
echo "  python evaluate.py checkpoints/model_best.pth"
echo ""
echo "To start the Gradio demo, run:"
echo "  python gradio_demo.py checkpoints/model_best.pth"
