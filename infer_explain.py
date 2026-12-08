
import os
import json
import time
import argparse

import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt

from pathlib import Path
from PIL import Image
from torchvision import transforms

from models import build_model


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

IMAGE_SIZE = 224

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor()
])


def load_model(checkpoint_path):

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE
    )

    model_name = checkpoint["model_name"]

    model = build_model(model_name)

    model.load_state_dict(checkpoint["state_dict"])

    model = model.to(DEVICE)
    model.eval()

    return (
        model,
        checkpoint["temperature"],
        checkpoint["threshold"],
        model_name
    )


def fft_visualization(image_tensor):

    image = image_tensor.unsqueeze(0).to(DEVICE)

    fft = torch.fft.fft2(
        image.float(),
        dim=(-2, -1)
    )

    fft = torch.fft.fftshift(
        fft,
        dim=(-2, -1)
    )

    magnitude = torch.log1p(torch.abs(fft))

    spectrum = magnitude.mean(dim=1)[0]

    return spectrum.detach().cpu().numpy()


def gradcam(model, image_tensor):

    activations = []
    gradients = []

    target_layer = None

    for module in model.spatial.modules():
        if isinstance(module, torch.nn.Conv2d):
            target_layer = module

    if target_layer is None:
        return np.zeros((IMAGE_SIZE, IMAGE_SIZE))

    def forward_hook(module, input, output):
        activations.append(output)

    def backward_hook(module, grad_input, grad_output):
        gradients.append(grad_output[0])

    forward_handle = target_layer.register_forward_hook(
        forward_hook
    )

    backward_handle = target_layer.register_full_backward_hook(
        backward_hook
    )

    try:
        model.zero_grad()

        x = image_tensor.unsqueeze(0).to(DEVICE)

        output = model(x)

        target_class = output.argmax(dim=1).item()

        output[0, target_class].backward()

    finally:
        forward_handle.remove()
        backward_handle.remove()

    if not activations or not gradients:
        return np.zeros((IMAGE_SIZE, IMAGE_SIZE))

    activation = activations[0]
    gradient = gradients[0]

    weights = gradient.mean(
        dim=(2, 3),
        keepdim=True
    )

    cam = (weights * activation).sum(dim=1)

    cam = torch.relu(cam)

    cam = torch.nn.functional.interpolate(
        cam.unsqueeze(1),
        size=(IMAGE_SIZE, IMAGE_SIZE),
        mode="bilinear",
        align_corners=False
    )[0, 0]

    cam = cam.detach().cpu().numpy()

    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)

    return cam


def predict_image(model, temperature, threshold, model_name, image):

    image_tensor = transform(image)

    x = image_tensor.unsqueeze(0).to(DEVICE)

    start = time.time()

    model.eval()

    with torch.no_grad():

        logits = model(x)

        probabilities = torch.softmax(
            logits / temperature,
            dim=1
        )[0]

    fake_probability = float(probabilities[0])
    real_probability = float(probabilities[1])

    prediction = (
        "REAL" if real_probability >= threshold else "FAKE"
    )

    confidence = (
        real_probability if prediction == "REAL"
        else fake_probability
    )

    elapsed = time.time() - start

    result = {
        "prediction": prediction,
        "confidence_percent": round(confidence * 100, 2),
        "fake_prob_percent": round(fake_probability * 100, 2),
        "threshold": round(float(threshold), 4),
        "seconds": round(elapsed, 4),
        "model": model_name
    }

    cam = gradcam(model, image_tensor)
    spectrum = fft_visualization(image_tensor)

    original = np.array(
        image.resize((IMAGE_SIZE, IMAGE_SIZE))
    )

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(original)
    axes[0].set_title("Original Image")

    axes[1].imshow(original)
    axes[1].imshow(
        cam,
        cmap="jet",
        alpha=0.45
    )
    axes[1].set_title("Grad-CAM Explanation")

    axes[2].imshow(
        spectrum,
        cmap="inferno"
    )
    axes[2].set_title("Log-Magnitude FFT")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()

    output_path = RESULTS_DIR / "inference_xai.png"

    plt.savefig(output_path, dpi=300)
    plt.close(fig)

    return result, str(output_path)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        required=True
    )

    parser.add_argument(
        "--input",
        required=True
    )

    parser.add_argument(
        "--frames",
        type=int,
        default=10
    )

    args = parser.parse_args()

    model, temperature, threshold, model_name = load_model(
        args.checkpoint
    )

    input_path = args.input

    if not os.path.exists(input_path):
        raise FileNotFoundError(input_path)

    extension = os.path.splitext(input_path)[1].lower()

    video_extensions = [
        ".mp4", ".avi", ".mov", ".mkv"
    ]

    if extension in video_extensions:

        capture = cv2.VideoCapture(input_path)

        if not capture.isOpened():
            raise ValueError("Cannot open video.")

        frame_count = int(
            capture.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if frame_count <= 0:
            capture.release()
            raise ValueError("Video has no readable frames.")

        indices = np.linspace(
            0,
            frame_count - 1,
            min(args.frames, frame_count),
            dtype=int
        )

        probabilities = []
        explanation_frame = None

        start = time.time()

        for index in indices:

            capture.set(
                cv2.CAP_PROP_POS_FRAMES,
                int(index)
            )

            success, frame = capture.read()

            if not success:
                continue

            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            image = Image.fromarray(rgb)

            image_tensor = transform(image)

            with torch.no_grad():

                logits = model(
                    image_tensor.unsqueeze(0).to(DEVICE)
                )

                probs = torch.softmax(
                    logits / temperature,
                    dim=1
                )[0]

            probabilities.append(float(probs[0]))

            if explanation_frame is None:
                explanation_frame = image

        capture.release()

        if not probabilities:
            raise ValueError(
                "No video frames could be processed."
            )

        fake_probability = float(np.mean(probabilities))
        real_probability = 1.0 - fake_probability

        prediction = (
            "REAL" if real_probability >= threshold
            else "FAKE"
        )

        confidence = (
            real_probability if prediction == "REAL"
            else fake_probability
        )

        elapsed = time.time() - start

        result = {
            "prediction": prediction,
            "confidence_percent": round(confidence * 100, 2),
            "fake_prob_percent": round(fake_probability * 100, 2),
            "threshold": round(float(threshold), 4),
            "seconds": round(elapsed, 4),
            "frames_processed": len(probabilities),
            "model": model_name
        }

        if explanation_frame is not None:

            _, output_path = predict_image(
                model,
                temperature,
                threshold,
                model_name,
                explanation_frame
            )

        else:
            output_path = None

    else:

        image = Image.open(input_path).convert("RGB")

        result, output_path = predict_image(
            model,
            temperature,
            threshold,
            model_name,
            image
        )

    print("\nPREDICTION RESULT")
    print(json.dumps(result, indent=4))

    if output_path:
        print("\nExplainability image:", output_path)


if __name__ == "__main__":
    main()
