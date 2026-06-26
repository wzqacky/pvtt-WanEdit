import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage


def load_models(device):
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
    from transformers import SamModel, SamProcessor

    print("Loading GroundingDINO...")
    gdino_id = "IDEA-Research/grounding-dino-base"
    gdino_processor = AutoProcessor.from_pretrained(gdino_id)
    gdino_model = AutoModelForZeroShotObjectDetection.from_pretrained(gdino_id).to(device)
    gdino_model.eval()

    print("Loading SAM...")
    sam_id = "facebook/sam-vit-large"
    sam_processor = SamProcessor.from_pretrained(sam_id)
    sam_model = SamModel.from_pretrained(sam_id).to(device)
    sam_model.eval()

    print("Models loaded.")
    return gdino_processor, gdino_model, sam_processor, sam_model


def detect_object(image, text_prompt, gdino_processor, gdino_model, device,
                  box_threshold=0.25, text_threshold=0.2):
    """Run GroundingDINO and return the best bounding box [x1, y1, x2, y2]."""
    inputs = gdino_processor(images=image, text=text_prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = gdino_model(**inputs)

    results = gdino_processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=box_threshold,
        text_threshold=text_threshold,
        target_sizes=[image.size[::-1]],  # (H, W)
    )[0]

    if len(results["boxes"]) == 0:
        return None

    # Pick the highest-scoring box
    best_idx = results["scores"].argmax().item()
    box = results["boxes"][best_idx].cpu().numpy()  # [x1, y1, x2, y2]
    score = results["scores"][best_idx].item()
    label = results["labels"][best_idx]
    return box, score, label


def segment_with_sam(image, box, sam_processor, sam_model, device, fill=True):
    """Run SAM with a bounding-box prompt and return a binary mask (H, W)."""
    input_boxes = [[[float(v) for v in box]]]  # nested list for SAM processor
    inputs = sam_processor(image, input_boxes=input_boxes, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = sam_model(**inputs)

    # transformers 5.x: pred_masks is (batch, point_batch, num_masks, H, W)
    # Squeeze point_batch dim and add channel dim to match expected (batch, num_masks, 1, H, W)
    pred_masks = outputs.pred_masks.cpu()
    if pred_masks.dim() == 5:
        pred_masks = pred_masks.squeeze(1).unsqueeze(2)

    masks = sam_processor.image_processor.post_process_masks(
        pred_masks,
        inputs["original_sizes"].cpu(),
        inputs["reshaped_input_sizes"].cpu(),
    )[0]  # (num_masks, 1, H, W)

    # Pick the mask with the highest IoU score
    best_idx = outputs.iou_scores.cpu().squeeze().argmax().item()
    mask = masks[best_idx].squeeze().numpy().astype(np.uint8) * 255  # (H, W)

    if fill:
        mask = ndimage.binary_fill_holes(mask)
    return mask


def extract_object_prompt(sample_dir, csv_prompts):
    """Get object prompt from pipeline_metadata.json, fallback to CSV."""
    meta_path = os.path.join(sample_dir, "pipeline_metadata.json")
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        prompt = meta.get("object_prompt", "")
        if prompt:
            # Clean up: remove trailing dots, lowercase
            return prompt.rstrip(".").strip()

    # Fallback: extract from CSV prompt like "a video with blue hoodie"
    sample_name = os.path.basename(sample_dir)
    csv_prompt = csv_prompts.get(sample_name, "")
    if "with " in csv_prompt:
        return csv_prompt.split("with ", 1)[1].rstrip(".").strip()
    return csv_prompt


def load_csv_prompts(dataset_dir):
    """Load sample_name -> prompt mapping from metadata.csv."""
    csv_path = os.path.join(dataset_dir, "metadata.csv")
    prompts = {}
    if not os.path.exists(csv_path):
        return prompts
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            # video column is like "000007_4350974897/target.mp4"
            sample_name = row["video"].split("/")[0]
            prompts[sample_name] = row.get("prompt", "")
    return prompts


def main():
    parser = argparse.ArgumentParser(description="Generate reference masks using GroundingDINO + SAM")
    parser.add_argument("--dataset_dir", type=str, required=True, help="Path to dataset directory")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--box_threshold", type=float, default=0.2)
    parser.add_argument("--text_threshold", type=float, default=0.2)
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing masks")
    parser.add_argument("--output_name", type=str, default="reference_mask.png", help="Output mask filename")
    args = parser.parse_args()

    dataset_dir = args.dataset_dir
    csv_prompts = load_csv_prompts(dataset_dir)

    # Collect sample directories
    sample_dirs = sorted([
        os.path.join(dataset_dir, d)
        for d in os.listdir(dataset_dir)
        if os.path.isdir(os.path.join(dataset_dir, d))
    ])
    print(f"Found {len(sample_dirs)} samples in {dataset_dir}")

    # Filter out samples that already have masks (unless --overwrite)
    if not args.overwrite:
        before = len(sample_dirs)
        sample_dirs = [d for d in sample_dirs if not os.path.exists(os.path.join(d, args.output_name))]
        skipped = before - len(sample_dirs)
        if skipped:
            print(f"Skipping {skipped} samples with existing masks (use --overwrite to redo)")
    print(f"Processing {len(sample_dirs)} samples")

    if not sample_dirs:
        print("Nothing to do.")
        return

    gdino_processor, gdino_model, sam_processor, sam_model = load_models(args.device)

    success, fail_no_image, fail_no_detect, fail_error = 0, 0, 0, 0

    for i, sample_dir in enumerate(sample_dirs):
        sample_name = os.path.basename(sample_dir)
        ref_path = os.path.join(sample_dir, "reference_image.jpg")
        if not os.path.exists(ref_path):
            ref_path = os.path.join(sample_dir, "reference_image.png")
        if not os.path.exists(ref_path):
            fail_no_image += 1
            continue

        object_prompt = extract_object_prompt(sample_dir, csv_prompts)
        if not object_prompt:
            print(f"  [{i+1}/{len(sample_dirs)}] {sample_name}: no prompt found, skipping")
            fail_no_detect += 1
            continue

        try:
            image = Image.open(ref_path).convert("RGB")

            result = detect_object(
                image, object_prompt,
                gdino_processor, gdino_model, args.device,
                args.box_threshold, args.text_threshold,
            )
            if result is None:
                # Retry with lower threshold
                result = detect_object(
                    image, object_prompt,
                    gdino_processor, gdino_model, args.device,
                    box_threshold=0.1, text_threshold=0.1,
                )
            if result is None:
                print(f"  [{i+1}/{len(sample_dirs)}] {sample_name}: no detection for \"{object_prompt}\", saving zeros mask")
                mask = np.zeros((image.size[1], image.size[0]), dtype=np.uint8)
                fail_no_detect += 1
            else:
                box, score, label = result
                mask = segment_with_sam(image, box, sam_processor, sam_model, args.device)

            out_path = os.path.join(sample_dir, args.output_name)
            Image.fromarray(mask).save(out_path)
            success += 1

            out_path = os.path.join(sample_dir, "reference_image_wobg.png")
            mask = np.stack([mask,mask,mask],-1)
            masked_img = (mask * image).astype(np.uint8)
            Image.fromarray(masked_img).save(out_path)

            if (i + 1) % 10 == 0 or i == 0:
                if result is not None:
                    print(f"  [{i+1}/{len(sample_dirs)}] {sample_name}: \"{object_prompt}\" -> score={score:.2f}, saved {args.output_name}")

        except Exception as e:
            print(f"  [{i+1}/{len(sample_dirs)}] {sample_name}: ERROR {e}")
            fail_error += 1

    print(f"\nDone: {success} masks generated, {fail_no_image} no image, {fail_no_detect} no detection, {fail_error} errors")


if __name__ == "__main__":
    main()
