import argparse
import json
import os

import imageio
import numpy as np
import torch
from PIL import Image

from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline
from diffsynth.utils.data import VideoData, save_video


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Wan2.1-VACE-14B on the PVTT evaluation dataset.")
    parser.add_argument("--dataset_dir", type=str, required=True,
                        help="Path to pvtt_evaluation_datasets/version_2")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Root directory to save generated videos")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_tiled", action="store_true",
                        help="Disable tiled VAE (not recommended for 14B)")
    parser.add_argument("--debug_masked_video", action="store_true",
                        help="Save masked source video as masked_input.mp4 for visual inspection")
    return parser.parse_args()


def round_down_frames(n):
    """Round n down to the nearest (4k+1) to satisfy VACE's temporal constraint."""
    return ((n - 1) // 4) * 4 + 1


def apply_mask_to_video(frames, mask_frames):
    """Zero out the product region in each source frame using the corresponding mask.

    mask_frames: white (255) = product region to erase, black (0) = background to keep.
    Returns a list of PIL Images with the product region blacked out.
    """
    result = []
    for frame, mask in zip(frames, mask_frames):
        mask_gray = np.array(mask.convert("L")).astype(np.float32) / 255.0  # [0, 1]
        keep = 1.0 - mask_gray                                               # 1=background, 0=product
        frame_arr = np.array(frame.convert("RGB")).astype(np.float32)
        frame_arr *= keep[..., None]
        result.append(Image.fromarray(frame_arr.clip(0, 255).astype(np.uint8)))
    return result


def save_debug_video(frames, path, fps=16):
    """Save a list of PIL Images as an MP4 using imageio for visual inspection."""
    writer = imageio.get_writer(path, fps=fps, codec="libx264", quality=5)
    for frame in frames:
        writer.append_data(np.array(frame.convert("RGB")))
    writer.close()


def main():
    args = parse_args()

    prompt_path = os.path.join(args.dataset_dir, "edit_prompt", "easy.json")
    videos_dir = os.path.join(args.dataset_dir, "videos")
    masks_dir = os.path.join(args.dataset_dir, "masks")
    product_images_dir = os.path.join(args.dataset_dir, "product_images")

    with open(prompt_path) as f:
        entries = json.load(f)

    print(f"Loaded {len(entries)} evaluation entries.")

    # Load the base pipeline
    vram_config = {
        "offload_dtype": "disk",
        "offload_device": "disk",
        "onload_dtype": torch.bfloat16,
        "onload_device": "cpu",
        "preparing_dtype": torch.bfloat16,
        "preparing_device": "cuda",
        "computation_dtype": torch.bfloat16,
        "computation_device": "cuda",
    }

    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device="cuda",
        model_configs=[
            ModelConfig(model_id="Wan-AI/Wan2.1-VACE-14B", origin_file_pattern="diffusion_pytorch_model*.safetensors", **vram_config),
            ModelConfig(model_id="Wan-AI/Wan2.1-VACE-14B", origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth", **vram_config),
            ModelConfig(model_id="Wan-AI/Wan2.1-VACE-14B", origin_file_pattern="Wan2.1_VAE.pth", **vram_config),
        ],
        tokenizer_config=ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", origin_file_pattern="google/umt5-xxl/", **vram_config),
        vram_limit=torch.cuda.mem_get_info("cuda")[1] / (1024 ** 3) - 2,
    )

    tiled = not args.no_tiled

    for idx, entry in enumerate(entries):
        entry_id = entry["id"]
        save_dir = os.path.join(args.output_dir, entry["save_dir"])
        output_path = os.path.join(save_dir, "output.mp4")

        if os.path.exists(output_path):
            print(f"[{idx+1}/{len(entries)}] Skip (exists): {entry_id}")
            continue

        print(f"[{idx+1}/{len(entries)}] Processing: {entry_id}")

        H = (entry["video_height"] // 16) * 16
        W = (entry["video_width"] // 16) * 16
        num_frames = round_down_frames(entry["video_frames"])

        # Load source video frames
        video_path = os.path.join(videos_dir, entry["video_name"] + ".mp4")
        src_video = VideoData(video_path, height=H, width=W)
        src_frames = [src_video[i] for i in range(num_frames)]

        # Load per-frame masks
        mask_folder = os.path.join(masks_dir, entry["video_name"])
        mask_video = VideoData(image_folder=mask_folder, height=H, width=W)
        mask_frames = [mask_video[i] for i in range(num_frames)]

        # Zero out the product region in source frames
        masked_frames = apply_mask_to_video(src_frames, mask_frames)

        if args.debug_masked_video:
            os.makedirs(save_dir, exist_ok=True)
            save_debug_video(masked_frames, os.path.join(save_dir, "masked_input.mp4"), fps=16)
            save_debug_video(mask_frames, os.path.join(save_dir, "mask.mp4"), fps=16)
            print(f"  Debug → {save_dir}/masked_input.mp4, mask.mp4")

        # Load reference product image
        ref_image = Image.open(
            os.path.join(product_images_dir, entry["inference_image_id"])
        ).convert("RGB").resize((W, H))

        os.makedirs(save_dir, exist_ok=True)

        output = pipe(
            prompt=entry["target_prompt"],
            negative_prompt=entry["negative_prompt"],
            vace_video=masked_frames,
            vace_video_mask=mask_frames,
            vace_reference_image=ref_image,
            height=H,
            width=W,
            num_frames=num_frames,
            seed=args.seed,
            tiled=tiled,
            num_inference_steps=30
        )

        save_video(output, output_path, fps=16, quality=5)
        print(f"  Saved → {output_path}")

    print("Done.")


if __name__ == "__main__":
    main()
