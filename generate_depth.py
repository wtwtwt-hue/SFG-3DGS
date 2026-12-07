"""Generate Depth Anything V2 monocular depth priors for a 3DGS scene."""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene_path", required=True, help="Scene root containing the images directory")
    parser.add_argument("--image_dir", default=None, help="Input image directory; defaults to SCENE_PATH/images")
    parser.add_argument("--output_dir", default=None, help="Output directory; defaults to SCENE_PATH/depths")
    parser.add_argument("--model_id", default="depth-anything/Depth-Anything-V2-Base-hf")
    parser.add_argument("--local_model_dir", default="weights/Depth-Anything-V2-Base-hf")
    parser.add_argument("--endpoint", default=None, help="Optional Hugging Face-compatible mirror endpoint")
    parser.add_argument("--max_workers", type=int, default=4)
    return parser.parse_args()


def find_images(image_dir):
    extensions = {".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG"}
    return sorted(p for p in image_dir.iterdir() if p.suffix in extensions and p.is_file())


def main():
    args = parse_args()
    scene_path = Path(args.scene_path).expanduser().resolve()
    image_dir = Path(args.image_dir).expanduser().resolve() if args.image_dir else scene_path / "images"
    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else scene_path / "depths"
    local_model_dir = Path(args.local_model_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    local_model_dir.mkdir(parents=True, exist_ok=True)

    image_paths = find_images(image_dir)
    if not image_paths:
        raise FileNotFoundError(f"No PNG or JPEG images found in {image_dir}")

    if not (local_model_dir / "config.json").exists():
        download_kwargs = {
            "repo_id": args.model_id,
            "local_dir": str(local_model_dir),
            "max_workers": args.max_workers,
        }
        if args.endpoint:
            download_kwargs["endpoint"] = args.endpoint
        snapshot_download(**download_kwargs)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {args.model_id} on {device}")
    processor = AutoImageProcessor.from_pretrained(local_model_dir, local_files_only=True)
    model = AutoModelForDepthEstimation.from_pretrained(local_model_dir, local_files_only=True)
    model.to(device).eval()

    with torch.no_grad():
        for index, image_path in enumerate(image_paths, 1):
            image = Image.open(image_path).convert("RGB")
            width, height = image.size
            inputs = processor(images=image, return_tensors="pt").to(device)
            predicted_depth = model(**inputs).predicted_depth
            prediction = F.interpolate(
                predicted_depth.unsqueeze(1),
                size=(height, width),
                mode="bicubic",
                align_corners=False,
            ).squeeze()
            output_path = output_dir / f"{image_path.stem}.npy"
            np.save(output_path, prediction.cpu().numpy())
            print(f"[{index}/{len(image_paths)}] Saved {output_path}")


if __name__ == "__main__":
    main()
