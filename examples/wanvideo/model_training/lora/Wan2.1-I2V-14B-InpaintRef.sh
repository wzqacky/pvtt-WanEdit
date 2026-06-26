#!/bin/bash
# Wan2.1-I2V-1.4B Inpainting with Reference Image LoRA

# Activate conda environment
source /data/Anaconda3/etc/profile.d/conda.sh
conda activate diffsynth

export HF_ENDPOINT="https://hf-mirror.com/"
export MODELSCOPE_DOMAIN="www.modelscope.ai"
export CUDA_VISIBLE_DEVICES="3,5"

# Dataset paths
DATASET_BASE=datasets/masked_dataset_curation_20260308_2
METADATA_CSV=datasets/masked_dataset_curation_20260308_2/metadata.csv

# Training parameters
LEARNING_RATE=1e-4
NUM_EPOCHS=1
LORA_RANK=128
GRADIENT_ACCUM=4

# Output path
MODEL_NAME="Wan2.1-I2V-14B-InpaintRef"
OUTPUT_PATH="./models/train/${MODEL_NAME}"

echo "=========================================="
echo "Wan2.1-I2V-14B Inpainting with Reference Image Training"
echo "=========================================="
echo "Model: Wan2.1-I2V-14B"
echo "Dataset: ${DATASET_BASE}"
echo "Metadata: ${METADATA_CSV}"
echo "Output: ${OUTPUT_PATH}"
echo "Python: $(which python)"
echo "=========================================="

accelerate launch \
  --config_file examples/wanvideo/model_training/full/accelerate_config_14B.yaml \
  examples/wanvideo/model_training/train.py \
  --initialize_model_on_cpu \
  --dataset_base_path "${DATASET_BASE}" \
  --dataset_metadata_path "${METADATA_CSV}" \
  --data_file_keys "video,source_video,reference_image,mask" \
  --dataset_repeat 100 \
  --model_id_with_origin_paths "Wan-AI/Wan2.1-I2V-14B-480P:diffusion_pytorch_model*.safetensors,Wan-AI/Wan2.1-I2V-14B-480P:models_t5_umt5-xxl-enc-bf16.pth,Wan-AI/Wan2.1-I2V-14B-480P:Wan2.1_VAE.pth,Wan-AI/Wan2.1-I2V-14B-480P:models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth" \
  --offload_models "Wan-AI/Wan2.1-I2V-14B-480P:models_t5_umt5-xxl-enc-bf16.pth,Wan-AI/Wan2.1-I2V-14B-480P:Wan2.1_VAE.pth,Wan-AI/Wan2.1-I2V-14B-480P:models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth" \
  --learning_rate ${LEARNING_RATE} \
  --num_epochs ${NUM_EPOCHS} \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path ${OUTPUT_PATH} \
  --lora_base_model "dit" \
  --lora_target_modules "q,k,v,o,ffn.0,ffn.2" \
  --lora_rank ${LORA_RANK} \
  --extra_inputs "source_video,inpaint_mask,reference_image" \
  --use_inpaint_concat \
  --use_channel_concat \
  --use_gradient_checkpointing_offload \

echo "Training complete! Output saved to: ${OUTPUT_PATH}"