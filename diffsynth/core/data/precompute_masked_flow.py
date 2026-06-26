"""
Precompute Masked Optical Flow for InpaintRef Training Dataset
==============================================================
For each sample in the dataset directory, computes RAFT optical flow between
consecutive frames of `target.mp4`, masks the flow to the product region using
`mask_video.mp4`, normalizes to [-1, 1], and saves a single consolidated
`flow_masked.npy` file per sample.

Output per sample:
  <sample_dir>/flow_masked.npy      : shape [T, 2, H, W], float32, values in [-1, 1]
  <sample_dir>/flow_masked_viz.mp4  : HSV-coloured flow video (if --viz)

Two operating modes
-------------------
Directory mode (default):
  python precompute_masked_flow.py --dataset_dir /path/to/dataset/

  Scans all subdirectories under dataset_dir. Each subdirectory must contain:
    target.mp4      - source video
    mask_video.mp4  - binary product mask video
  Saves flow_masked.npy (and optionally flow_masked_viz.mp4) inside each subdirectory.

CSV mode (use --metadata_csv):
  python precompute_masked_flow.py \\
      --metadata_csv  /path/to/metadata.csv \\
      --flow_dir      /path/to/flow_outputs \\
      --base_path     /path/to/dataset_root \\
      --video_col     source_video \\
      --mask_col      mask

  Reads video and mask paths from the CSV, saves one .npy per row to --flow_dir,
  and writes metadata_with_flow.csv (same directory as --metadata_csv) with a
  new `flow` column containing the saved .npy paths.

Requirements
------------
  pip install torch torchvision opencv-python numpy imageio[ffmpeg] pandas
"""

import argparse
import os
import numpy as np
import torch
import cv2
import imageio
from pathlib import Path


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def load_video_frames_rgb(video_path: str) -> tuple[list[np.ndarray], float]:
    """Read all frames as RGB uint8. Returns (frames, fps)."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 8.0
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames, fps


def load_mask_frames(mask_video_path: str) -> list[np.ndarray]:
    """
    Read mask video and return binary float32 masks, shape (H, W) per frame.
    Pixels > 127 → 1.0, else 0.0.
    """
    cap = cv2.VideoCapture(mask_video_path)
    masks = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        masks.append((gray > 127).astype(np.float32))
    cap.release()
    return masks


def frames_to_tensor(frames: list[np.ndarray], device: str) -> torch.Tensor:
    """(N, H, W, 3) uint8 RGB → (N, 3, H, W) float32 in [0, 1]."""
    arr = np.stack(frames, axis=0).astype(np.float32) / 255.0
    return torch.from_numpy(arr).permute(0, 3, 1, 2).to(device)


# ---------------------------------------------------------------------------
# RAFT
# ---------------------------------------------------------------------------

def load_raft(device: str):
    from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
    weights = Raft_Large_Weights.DEFAULT
    model = raft_large(weights=weights, progress=True).to(device).eval()
    return model


@torch.no_grad()
def compute_flow_raft(model, frame1: torch.Tensor, frame2: torch.Tensor,
                      num_iters: int = 20) -> np.ndarray:
    """
    frame1, frame2: (1, 3, H, W) float32 in [0, 1]
    Returns: (2, H, W) float32 raw pixel-space UV flow.
    """
    img1 = (frame1 * 255.0).clamp(0, 255)
    img2 = (frame2 * 255.0).clamp(0, 255)
    flow_predictions = model(img1, img2, num_flow_updates=num_iters)
    return flow_predictions[-1][0].cpu().numpy()  # (2, H, W)


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def flow_to_hsv_rgb(flow_uv: np.ndarray) -> np.ndarray:
    """
    (2, H, W) float32 → (H, W, 3) uint8 RGB.
    Hue = direction, Value = magnitude (normalised per-frame).
    """
    u, v = flow_uv[0], flow_uv[1]
    magnitude, angle = cv2.cartToPolar(u, v, angleInDegrees=True)
    hsv = np.zeros((*u.shape, 3), dtype=np.uint8)
    hsv[..., 0] = (angle / 2).astype(np.uint8)
    hsv[..., 1] = 255
    mag_norm = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)
    hsv[..., 2] = mag_norm.astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


# ---------------------------------------------------------------------------
# Per-sample processing
# ---------------------------------------------------------------------------

def process_sample(sample_dir: str, model, device: str,
                   num_iters: int, viz: bool) -> bool:
    """
    Process one sample directory. Returns True on success, False on skip.
    Expected files: target.mp4, mask_video.mp4
    """
    target_path = os.path.join(sample_dir, "target.mp4")
    mask_path = os.path.join(sample_dir, "mask_video.mp4")
    out_npy = os.path.join(sample_dir, "flow_masked.npy")
    out_viz = os.path.join(sample_dir, "flow_masked_viz.mp4")

    if not os.path.exists(target_path):
        print(f"  [SKIP] target.mp4 not found in {sample_dir}")
        return False
    if not os.path.exists(mask_path):
        print(f"  [SKIP] mask_video.mp4 not found in {sample_dir}")
        return False
    if os.path.exists(out_npy):
        print(f"  [SKIP] flow_masked.npy already exists in {sample_dir}")
        return False

    # Load
    frames, fps = load_video_frames_rgb(target_path)
    masks = load_mask_frames(mask_path)
    T = len(frames)

    if T < 2:
        print(f"  [SKIP] only {T} frame(s) in {sample_dir}")
        return False

    # Reconcile frame counts (mask video may differ by ±1 due to encoding)
    if len(masks) != T:
        masks = masks[:T] if len(masks) > T else masks + [masks[-1]] * (T - len(masks))

    H, W = frames[0].shape[:2]
    frame_tensors = frames_to_tensor(frames, device)

    flow_out = np.zeros((T, 2, H, W), dtype=np.float32)
    viz_frames = []

    for i in range(T - 1):
        f1 = frame_tensors[i:i + 1]
        f2 = frame_tensors[i + 1:i + 2]

        flow_uv = compute_flow_raft(model, f1, f2, num_iters=num_iters)  # (2, H, W)

        # Normalize to [-1, 1]: u /= W, v /= H
        flow_uv[0] /= W
        flow_uv[1] /= H

        # Mask to product region
        mask = masks[i]  # (H, W) binary float32
        flow_uv[0] *= mask
        flow_uv[1] *= mask

        flow_out[i] = flow_uv

        if viz:
            # Visualise raw (un-normalised) magnitude for better contrast
            viz_flow = flow_uv.copy()
            viz_flow[0] *= W
            viz_flow[1] *= H
            viz_frames.append(flow_to_hsv_rgb(viz_flow))

    # Last frame: copy from previous
    flow_out[T - 1] = flow_out[T - 2]
    if viz:
        viz_frames.append(viz_frames[-1].copy() if viz_frames else np.zeros((H, W, 3), dtype=np.uint8))

    # Save
    np.save(out_npy, flow_out)

    if viz and viz_frames:
        with imageio.get_writer(out_viz, fps=fps) as writer:
            for f in viz_frames:
                writer.append_data(f)

    return True


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def process_csv_mode(args, model, viz: bool):
    """
    CSV mode: read metadata CSV, compute flow per row, write updated CSV with
    a 'flow' column pointing to the saved .npy files.
    """
    import pandas as pd
    from pathlib import Path

    flow_dir = Path(args.flow_dir)
    flow_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.metadata_csv)
    for col in (args.video_col, args.mask_col):
        if col not in df.columns:
            raise ValueError(f"Column '{col}' not found in {args.metadata_csv}. "
                             f"Available: {list(df.columns)}")

    flow_paths = []
    n = len(df)
    ok, skipped, errors = 0, 0, 0

    for idx, row in df.iterrows():
        video_rel = row[args.video_col]
        mask_rel = row[args.mask_col]
        video_path = os.path.join(args.base_path, video_rel) if args.base_path else video_rel
        mask_path = os.path.join(args.base_path, mask_rel) if args.base_path else mask_rel

        npy_name = f"{Path(video_rel).stem}_{idx:06d}.npy"
        npy_path = flow_dir / npy_name

        if args.skip_existing and npy_path.exists():
            print(f"[{idx+1}/{n}] Skip (exists): {npy_name}")
            flow_paths.append(str(npy_path))
            skipped += 1
            continue

        frames, fps = load_video_frames_rgb(video_path)
        T = len(frames)
        masks_list = load_mask_frames(mask_path)
        if len(masks_list) != T:
            masks_list = (masks_list[:T] if len(masks_list) > T
                          else masks_list + [masks_list[-1]] * (T - len(masks_list)))

        H, W = frames[0].shape[:2]
        frame_tensors = frames_to_tensor(frames, args.device)

        flow_out = np.zeros((T, 2, H, W), dtype=np.float32)
        viz_frames_list = []

        try:
            for i in range(T - 1):
                f1 = frame_tensors[i:i + 1]
                f2 = frame_tensors[i + 1:i + 2]
                flow_uv = compute_flow_raft(model, f1, f2, num_iters=args.num_iters)
                flow_uv[0] /= W
                flow_uv[1] /= H
                mask = masks_list[i]
                flow_uv[0] *= mask
                flow_uv[1] *= mask
                flow_out[i] = flow_uv
                if viz:
                    viz_flow = flow_uv.copy()
                    viz_flow[0] *= W
                    viz_flow[1] *= H
                    viz_frames_list.append(flow_to_hsv_rgb(viz_flow))

            flow_out[T - 1] = flow_out[T - 2]
            np.save(str(npy_path), flow_out)

            if viz and viz_frames_list:
                viz_frames_list.append(viz_frames_list[-1].copy())
                viz_path = flow_dir / npy_name.replace(".npy", "_viz.mp4")
                with imageio.get_writer(str(viz_path), fps=fps) as writer:
                    for f in viz_frames_list:
                        writer.append_data(f)

            print(f"[{idx+1}/{n}] Saved {npy_name}  shape={flow_out.shape}  max|flow|={np.abs(flow_out).max():.4f}")
            flow_paths.append(str(npy_path))
            ok += 1
        except Exception as e:
            print(f"[{idx+1}/{n}] ERROR {video_rel}: {e}")
            flow_paths.append("")
            errors += 1

    df[args.output_flow_col] = flow_paths
    out_csv = Path(args.metadata_csv).parent / (Path(args.metadata_csv).stem + "_with_flow.csv")
    df.to_csv(str(out_csv), index=False)
    print(f"\nDone. {ok} ok, {skipped} skipped, {errors} errors.")
    print(f"Updated metadata → {out_csv}")
    print(f"Flow files → {flow_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Precompute masked optical flow for InpaintRef dataset"
    )
    # Directory mode
    parser.add_argument("--dataset_dir", default=None,
                        help="Root directory containing sample subdirectories (directory mode)")
    parser.add_argument("--sample", default=None,
                        help="Process a single sample by name (directory mode only)")
    # CSV mode
    parser.add_argument("--metadata_csv", default=None,
                        help="Path to metadata CSV (CSV mode). Activates CSV mode.")
    parser.add_argument("--flow_dir", default=None,
                        help="Directory to write .npy flow files (CSV mode)")
    parser.add_argument("--base_path", default="",
                        help="Base path prepended to relative CSV paths (CSV mode)")
    parser.add_argument("--video_col", default="source_video",
                        help="CSV column for source video paths (default: source_video)")
    parser.add_argument("--mask_col", default="mask",
                        help="CSV column for mask video paths (default: mask)")
    parser.add_argument("--output_flow_col", default="flow",
                        help="CSV column name to write flow paths into (default: flow)")
    parser.add_argument("--skip_existing", action="store_true", default=True,
                        help="Skip samples whose .npy already exists (default: True)")
    # Shared
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num_iters", type=int, default=20,
                        help="RAFT refinement iterations (default: 20)")
    parser.add_argument("--no_viz", action="store_true",
                        help="Skip saving the HSV visualization video")
    args = parser.parse_args()

    viz = not args.no_viz

    print(f"Device: {args.device}  |  Viz: {viz}")
    print(f"Loading RAFT on {args.device}...")
    model = load_raft(args.device)

    if args.metadata_csv is not None:
        # CSV mode
        if args.flow_dir is None:
            parser.error("--flow_dir is required in CSV mode")
        process_csv_mode(args, model, viz)
    else:
        # Directory mode
        if args.dataset_dir is None:
            parser.error("Either --dataset_dir or --metadata_csv must be provided")
        dataset_dir = os.path.abspath(args.dataset_dir)
        print(f"Dataset: {dataset_dir}")

        if args.sample:
            samples = [args.sample]
        else:
            samples = sorted(
                e for e in os.listdir(dataset_dir)
                if os.path.isdir(os.path.join(dataset_dir, e))
            )

        print(f"Processing {len(samples)} sample(s)...\n")
        ok, skipped = 0, 0
        for i, name in enumerate(samples):
            sample_dir = os.path.join(dataset_dir, name)
            print(f"[{i+1}/{len(samples)}] {name}")
            success = process_sample(sample_dir, model, args.device, args.num_iters, viz)
            if success:
                ok += 1
            else:
                skipped += 1

        print(f"\nDone. {ok} processed, {skipped} skipped.")
        print(f"Output per sample: flow_masked.npy  shape=(T, 2, H, W) float32 in [-1, 1]")
        if viz:
            print(f"                   flow_masked_viz.mp4  HSV flow visualization")


if __name__ == "__main__":
    main()
