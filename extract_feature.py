import argparse
import os

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision.models import ResNet50_Weights, resnet50
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(description="Extract cached ResNet50 features for a Flickr8k split.")
    parser.add_argument(
        "--split",
        choices=["train", "val", "test"],
        required=True,
        help="Dataset split to extract features for.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    cnn = resnet50(weights=ResNet50_Weights.DEFAULT)
    cnn = torch.nn.Sequential(*list(cnn.children())[:-1])
    cnn.eval()

    transform = ResNet50_Weights.DEFAULT.transforms()

    caption_file = f"flickr8k/{args.split}_captions.csv"
    output_file = f"flickr8k/{args.split}_features.npy"

    df = pd.read_csv(caption_file)
    image_names = df["image"].unique()

    features = {}
    for image_name in tqdm(image_names, desc=f"Extracting {args.split} features"):
        image_path = os.path.join("flickr8k/Images", image_name)
        image = Image.open(image_path).convert("RGB")
        image = transform(image).unsqueeze(0)

        with torch.no_grad():
            feature = cnn(image).squeeze().numpy()

        features[image_name] = feature

    np.save(output_file, features)
    print(f"Saved {len(features)} image features to {output_file}")


if __name__ == "__main__":
    main()
