import os
import argparse
import glob
import cv2
import numpy as np

from data_utils import read_all_frames, get_sharp_bboxes_from_mask

def convert(masked_input_frame, mask_video_frame):
    if len(mask_video_frame.shape) == 3:
        mask = cv2.cvtColor(mask_video_frame, cv2.COLOR_BGR2GRAY)
    mask = (mask > 128).astype(np.uint8)
    _, sharp_mask = get_sharp_bboxes_from_mask(mask)
    sharp_mask = np.stack([sharp_mask] * 3, axis=-1)
    masked_input_frame *= (1 - sharp_mask)
    sharp_mask = (sharp_mask * 255).astype(np.uint8)

    return masked_input_frame, sharp_mask

parser = argparse.ArgumentParser()
parser.add_argument("--data_dir", required=True, type=str)
args = parser.parse_args()

masked_input_paths = glob.glob(os.path.join(args.data_dir, "**/masked_input.mp4"))
mask_video_path = glob.glob(os.path.join(args.data_dir, "**/mask_video.mp4"))

for masked_input_path, mask_video_path in zip(masked_input_paths, mask_video_path):
    parent_dir = os.path.dirname(masked_input_path)
    masked_input, fps = read_all_frames(masked_input_path)
    mask_video, _ = read_all_frames(mask_video_path)

    # Setup video writer
    H, W = masked_input[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    output_path = f"{parent_dir}/masked_input_bbox.mp4"
    out1 = cv2.VideoWriter(output_path, fourcc, fps, (W, H))

    output_path = f"{parent_dir}/mask_video_bbox.mp4"
    out2 = cv2.VideoWriter(output_path, fourcc, fps, (W, H))

    for masked_input_frame, mask_video_frame in zip(masked_input, mask_video):
        new_masked_input_frame, new_mask_video_frame = convert(masked_input_frame, mask_video_frame)
        out1.write(new_masked_input_frame)
        out2.write(new_mask_video_frame)
    out1.release()
    out2.release()
