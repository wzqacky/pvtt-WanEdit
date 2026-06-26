import argparse
from pathlib import Path
import pandas as pd
import torch
from PIL import Image
import numpy as np
from diffsynth.utils.data import save_video, VideoData
from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig
from diffsynth.models.wan_video_dit import MLP
from diffsynth.core import load_state_dict

def build_additional_modules(pipe, args):
    # Add default modules for accepting reference images
    # Extend patch_embedding from d to d*2 + m channels

    if args.use_ref_patch_embedding:
        pipe.dit.ref_patch_embedding = torch.nn.Conv3d(
            pipe.dit.in_dim, pipe.dit.dim,
            kernel_size=tuple(pipe.dit.patch_size),
            stride=tuple(pipe.dit.patch_size),
        ).to(dtype=torch.bfloat16, device="cuda")

    # Load LoRA weights (ignores non-LoRA keys like ref_conv.*, img_emb.*, patch_embedding.*)
    pipe.load_lora(pipe.dit, args.checkpoint, alpha=1)

    # Load ref_conv, img_emb, patch_embedding weights, and LoRA weights into the DiT
    state_dict = load_state_dict(args.checkpoint, torch_dtype=torch.bfloat16, device="cuda")

    non_lora_keys = {k: v for k, v in state_dict.items() if "lora" not in k}
    print(f"Non-LoRA modules loaded: {list(non_lora_keys.keys())}")
    pipe.dit.load_state_dict(non_lora_keys, strict=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate Wan2.1-T2V-1.3B customized model")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to the trained checkpoint")
    parser.add_argument("--val_metadata_path", type=str, required=True, help="Path to the validation dataset metadata csv file")
    parser.add_argument("--use_ref_patch_embedding", action="store_true", help="Add an independent Conv3d patch embedding module for VAE-based reference conditioning")
    parser.add_argument("--use_channel_concat", default=False, action="store_true", help="Prepend reference image in channel dimension")
    parser.add_argument("--output_dir", type=str, default="validation_results", help="Directory to save validation results")
    args = parser.parse_args()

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
            ModelConfig(model_id="Wan-AI/Wan2.1-I2V-14B-480P", origin_file_pattern="diffusion_pytorch_model*.safetensors", **vram_config),
            ModelConfig(model_id="Wan-AI/Wan2.1-I2V-14B-480P", origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth", **vram_config),
            ModelConfig(model_id="Wan-AI/Wan2.1-I2V-14B-480P", origin_file_pattern="Wan2.1_VAE.pth", **vram_config),
            ModelConfig(model_id="Wan-AI/Wan2.1-I2V-14B-480P", origin_file_pattern="models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth", **vram_config),
        ],
        vram_limit=torch.cuda.mem_get_info("cuda")[1] / (1024 ** 3) - 2,
    )

    # Add additional modules
    build_additional_modules(pipe, args)

    # Prepare the validation dataset
    val_dataset = Path(args.val_metadata_path).parent

    metadata = pd.read_csv(args.val_metadata_path)

    output_video_path = Path(f"{args.output_dir}")
    output_video_path.mkdir(parents=True, exist_ok=True)

    for idx, row in metadata.iterrows():

        parts = Path(row['source_video']).parts[0].split("_")
        output_video_file = f"{output_video_path}/{parts[0]}_{parts[1]}_pred.mp4"
        if Path(output_video_file).exists():
            print(f"[{idx+1}/{len(metadata)}] Skipping {output_video_file} as it already exists.")
            continue

        prompt = row['prompt']
        if "reference_mask" in row:
            reference_mask_path = f"{val_dataset}/{row['reference_mask']}"
            reference_mask = Image.open(reference_mask_path)
        else:
            reference_mask_path = None
            reference_mask = None

        reference_image_path = f"{val_dataset}/{row['reference_image']}"
        source_video_path = f"{val_dataset}/{row['source_video']}"
        mask_path = f"{val_dataset}/{row['mask']}"

        reference_image = Image.open(reference_image_path)
        if reference_image.mode == "RGBA":
            reference_image = reference_image.convert("RGB")
        source_video = VideoData(source_video_path)
        inpaint_mask = VideoData(mask_path)

        num_frames = len(source_video)
        w, h = source_video[0].size[0], source_video[0].size[1]

        video = pipe(
            prompt=prompt,
            negative_prompt="blurry, low quality, distorted, artifacts",
            source_video=source_video,
            inpaint_mask=inpaint_mask,
            use_channel_concat=args.use_channel_concat,
            height=h, width=w, num_frames=num_frames,
            reference_image=reference_image,
            reference_mask = reference_mask,
            seed=1, tiled=True
        )

        save_video(video, output_video_file, fps=16, quality=8)
        print(f"[{idx+1}/{len(metadata)}] Saved: {output_video_file}")
