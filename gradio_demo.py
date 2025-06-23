import os
import argparse

import gradio as gr
import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
from torchvision import transforms
import matplotlib.pyplot as plt
from mambavision.models import create_model

from config import Config
from dataset import load_class_names


class FlowerClassifier:
    def __init__(self, checkpoint_path, config_path=None):
        """Initialize flower classifier"""
        # Load config
        if config_path and os.path.exists(config_path):
            self.config = Config.load(config_path)
        else:
            self.config = Config()

        # Load class names
        class_names_file = os.path.join(
            self.config.data.data_dir, self.config.data.class_names_file
        )
        self.class_names = load_class_names(class_names_file)

        # Build model
        self.model = create_model(
            self.config.model.name,
            pretrained=False,
            num_classes=self.config.model.num_classes,
            drop_rate=0.0,
            drop_path_rate=0.0,
        )

        # Load checkpoint
        checkpoint = torch.load(
            checkpoint_path, map_location="cuda", weights_only=False
        )
        if "state_dict" in checkpoint:
            self.model.load_state_dict(checkpoint["state_dict"])
        else:
            self.model.load_state_dict(checkpoint)

        self.model = self.model.cuda()
        self.model.eval()

        # Build transform
        self.transform = transforms.Compose(
            [
                transforms.Resize(int(self.config.data.img_size * 1.14)),
                transforms.CenterCrop(self.config.data.img_size),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )

        print("Model loaded successfully!")
        print(f"Classes: {', '.join(self.class_names)}")

    @torch.no_grad()
    def predict(self, image):
        """Predict flower class from image"""
        if image is None:
            return None, None

        # Convert to PIL Image if needed
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image).convert("RGB")

        # Preprocess image
        input_tensor = self.transform(image).unsqueeze(0).cuda()

        # Forward pass
        outputs = self.model(input_tensor)
        probs = F.softmax(outputs, dim=1)

        # Get top 5 predictions
        top5_probs, top5_indices = probs[0].topk(5)

        # Create results dictionary
        results = {}
        for i in range(5):
            class_idx = top5_indices[i].item()
            class_name = self.class_names[class_idx]
            confidence = top5_probs[i].item()
            results[class_name] = float(confidence)

        # Create visualization
        fig = self.create_visualization(results)

        return results, fig

    def create_visualization(self, results):
        """Create bar chart visualization of predictions"""
        fig, ax = plt.subplots(figsize=(10, 6))

        classes = list(results.keys())
        confidences = list(results.values())

        # Create horizontal bar chart
        bars = ax.barh(classes, confidences)

        # Color bars based on confidence
        colors = plt.cm.RdYlGn([c for c in confidences])
        for bar, color in zip(bars, colors):
            bar.set_color(color)

        # Add value labels
        for i, conf in enumerate(confidences):
            ax.text(conf + 0.01, i, f"{conf:.2%}", va="center", fontsize=12)

        ax.set_xlabel("Confidence", fontsize=14)
        ax.set_title("Top 5 Predictions", fontsize=16)
        ax.set_xlim(0, 1.1)
        plt.tight_layout()

        return fig


def create_gradio_interface(classifier):
    """Create Gradio interface"""
    # Define interface
    with gr.Blocks(title="MambaVision 花朵分类") as demo:
        gr.Markdown("""
        # 🌸 MambaVision 花朵分类演示
        
        上传一张花朵图片，模型将识别花朵的种类。
        
        支持的花朵类别：康乃馨、鸢尾花、风铃草、金英花、玫瑰、落新妇、
        郁金香、金盏花、蒲公英、金鸡菊、黑眼菊、睡莲、向日葵、雏菊
        """)

        with gr.Row():
            with gr.Column():
                input_image = gr.Image(label="上传图片", type="pil")

                with gr.Row():
                    clear_btn = gr.Button("清除", variant="secondary")
                    submit_btn = gr.Button("识别", variant="primary")

                # Example images
                gr.Examples(
                    examples=[
                        ["examples/rose.jpg"],
                        ["examples/sunflower.jpg"],
                        ["examples/daisy.jpg"],
                    ],
                    inputs=input_image,
                    label="示例图片",
                )

            with gr.Column():
                output_labels = gr.Label(label="预测结果", num_top_classes=5)
                output_plot = gr.Plot(label="置信度分布")

        # Event handlers
        submit_btn.click(
            fn=classifier.predict,
            inputs=[input_image],
            outputs=[output_labels, output_plot],
        )

        clear_btn.click(
            fn=lambda: (None, None, None),
            inputs=[],
            outputs=[input_image, output_labels, output_plot],
        )

    return demo


def main():
    parser = argparse.ArgumentParser(
        description="Gradio demo for flower classification"
    )
    parser.add_argument("checkpoint", type=str, help="Path to checkpoint")
    parser.add_argument("--config", type=str, default=None, help="Path to config file")
    parser.add_argument("--port", type=int, default=7860, help="Port to run the demo")
    parser.add_argument(
        "--share", action="store_true", help="Create a public shareable link"
    )

    args = parser.parse_args()

    # Initialize classifier
    classifier = FlowerClassifier(args.checkpoint, args.config)

    # Create interface
    demo = create_gradio_interface(classifier)

    # Launch demo
    demo.launch(server_port=args.port, share=args.share, server_name="0.0.0.0")


if __name__ == "__main__":
    main()
