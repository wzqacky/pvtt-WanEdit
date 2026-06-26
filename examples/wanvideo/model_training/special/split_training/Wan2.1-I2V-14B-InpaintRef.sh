#!/bin/bash
source /data/Anaconda3/etc/profile.d/conda.sh
conda activate diffsynth

export HF_ENDPOINT="https://hf-mirror.com/"

# Dataset paths
DATASET_BASE=datasets/masked_dataset_curation_20260308_2
METADATA_CSV=datasets/masked_dataset_curation_20260308_2/metadata.csv

# Training parameters
LEARNING_RATE=1e-4
NUM_EPOCHS=1
LORA_RANK=128
GRADIENT_ACCUM=1

# Output paths
MODEL_NAME="Wan2.1-I2V-14B-InpaintRef_noskiploss_refpatchemb_revertmask_perceptualw1.0maxt0.5_nframes1"
CACHE_PATH="./models/train/${MODEL_NAME}_split_cache"
OUTPUT_PATH="./models/train/${MODEL_NAME}_split"

echo "=========================================="
echo "Wan2.1-I2V-14B InpaintRef LoRA — Split Training"
echo "=========================================="
echo "Pass 1 cache: ${CACHE_PATH}"
echo "Pass 2 output: ${OUTPUT_PATH}"
echo "=========================================="

echo ""
echo "[Pass 1] Preprocessing dataset → ${CACHE_PATH}"
echo ""

# Pass 1: single GPU, ~13 GB peak (DiT offloaded, only VAE + T5 + CLIP on GPU)
if [ -d "${CACHE_PATH}" ] && [ "$(ls -A ${CACHE_PATH})" ]; then
    echo ""
    echo "[Pass 1] Cache directory already exists and is not empty: ${CACHE_PATH}"
    echo "[Pass 1] Skipping preprocessing phase."
    echo ""
else
  CUDA_VISIBLE_DEVICES="1" accelerate launch \
    --num_processes 1 \
    --mixed_precision bf16 \
    examples/wanvideo/model_training/train.py \
    --dataset_base_path "${DATASET_BASE}" \
    --dataset_metadata_path "${METADATA_CSV}" \
    --data_file_keys "video,source_video,mask,reference_image" \
    --dataset_repeat 1 \
    --model_id_with_origin_paths "Wan-AI/Wan2.1-I2V-14B-480P:diffusion_pytorch_model*.safetensors,Wan-AI/Wan2.1-I2V-14B-480P:models_t5_umt5-xxl-enc-bf16.pth,Wan-AI/Wan2.1-I2V-14B-480P:Wan2.1_VAE.pth,Wan-AI/Wan2.1-I2V-14B-480P:models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth" \
    --remove_prefix_in_ckpt "pipe.dit." \
    --output_path "${CACHE_PATH}" \
    --extra_inputs "source_video,inpaint_mask,reference_image" \
    --use_ref_patch_emb \
    --use_inpaint_concat \
    --perceptual_loss_weight 1.0 \
    --perceptual_loss_max_t 0.5 \
    --perceptual_loss_n_frames 1 \
    --task "sft:data_process" \
    --offload_models "Wan-AI/Wan2.1-I2V-14B-480P:diffusion_pytorch_model*.safetensors" \
    --use_gradient_checkpointing_offload
fi

echo ""
echo "[Pass 1] Done. Cache saved to: ${CACHE_PATH}"
echo ""

echo "[Pass 2] Training DiT LoRA → ${OUTPUT_PATH}"
echo ""

# Pass 2: ZeRO-3 across all 8 GPUs — shards the 14B DiT (~28 GB bf16) to ~3.5 GB
# per GPU, leaving headroom for activations on each 32 GB card. T5/VAE/CLIP are
# still loaded but immediately offloaded to disk since all data is pre-cached.
CUDA_VISIBLE_DEVICES="1,3" accelerate launch \
  --config_file examples/wanvideo/model_training/full/accelerate_config_zero3.yaml \
  examples/wanvideo/model_training/train.py \
  --dataset_base_path "${CACHE_PATH}" \
  --dataset_repeat 50 \
  --model_id_with_origin_paths "Wan-AI/Wan2.1-I2V-14B-480P:diffusion_pytorch_model*.safetensors,Wan-AI/Wan2.1-I2V-14B-480P:models_t5_umt5-xxl-enc-bf16.pth,Wan-AI/Wan2.1-I2V-14B-480P:Wan2.1_VAE.pth,Wan-AI/Wan2.1-I2V-14B-480P:models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth" \
  --learning_rate ${LEARNING_RATE} \
  --num_epochs ${NUM_EPOCHS} \
  --gradient_accumulation_steps ${GRADIENT_ACCUM} \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "${OUTPUT_PATH}" \
  --lora_base_model "dit" \
  --lora_target_modules "q,k,v,o,ffn.0,ffn.2" \
  --lora_rank ${LORA_RANK} \
  --extra_inputs "source_video,inpaint_mask,reference_image" \
  --use_ref_patch_emb \
  --use_inpaint_concat \
  --perceptual_loss_weight 1.0 \
  --perceptual_loss_max_t 0.5 \
  --perceptual_loss_n_frames 1 \
  --task "sft:train" \
  --offload_models "Wan-AI/Wan2.1-I2V-14B-480P:models_t5_umt5-xxl-enc-bf16.pth,Wan-AI/Wan2.1-I2V-14B-480P:models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth" \
  --initialize_model_on_cpu \
  --use_gradient_checkpointing_offload

echo ""
echo "Training complete! Output saved to: ${OUTPUT_PATH}"
