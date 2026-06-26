#!/bin/bash
# Run Wan2.1-VACE-14B inference over the full PVTT v2 evaluation dataset.
#
# Usage:
#   bash run_vace_pvtt_eval.sh <output_dir> [options]
#
# Examples:
#   bash run_vace_pvtt_eval.sh validation_results/vace14b-pvtt

set -euo pipefail
export CUDA_VISIBLE_DEVICES="7"

DATASET_DIR="/data/datasets/pvtt_evaluation_datasets/version_2"
OUTPUT_DIR="${1:?Usage: $0 <output_dir> [extra args...]}"
shift  # remaining args forwarded to the Python script

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

cd "$REPO_ROOT"

python examples/wanvideo/model_inference/Wan2.1-VACE-14B-pvtt-eval.py \
    --dataset_dir "$DATASET_DIR" \
    --output_dir  "$OUTPUT_DIR" \
    --debug_masked_video \
    "$@"
