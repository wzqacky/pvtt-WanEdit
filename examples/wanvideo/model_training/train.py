import torch, os, argparse, accelerate, warnings
from collections import OrderedDict
from diffsynth.core import UnifiedDataset
from diffsynth.core.data.operators import LoadVideo, LoadAudio, ImageCropAndResize, ToAbsolutePath
from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig
from diffsynth.diffusion import *
os.environ["TOKENIZERS_PARALLELISM"] = "false"


class WanTrainingModule(DiffusionTrainingModule):
    def __init__(
        self,
        model_paths=None, model_id_with_origin_paths=None,
        tokenizer_path=None, audio_processor_path=None,
        trainable_models=None,
        lora_base_model=None, lora_target_modules="", lora_rank=32, lora_checkpoint=None,
        preset_lora_path=None, preset_lora_model=None,
        use_gradient_checkpointing=True,
        use_gradient_checkpointing_offload=False,
        extra_inputs=None,
        fp8_models=None,
        offload_models=None,
        device="cpu",
        task="sft",
        max_timestep_boundary=1.0,
        min_timestep_boundary=0.0,
        use_ref_patch_embedding=False,
        use_inpaint_concat=False,
        bg_loss_weight=1.0,
        perceptual_loss_weight=0.0,
        perceptual_loss_max_t=0.5,
        perceptual_loss_n_frames=1,
    ):
        super().__init__()
        # Warning
        if not use_gradient_checkpointing:
            warnings.warn("Gradient checkpointing is detected as disabled. To prevent out-of-memory errors, the training framework will forcibly enable gradient checkpointing.")
            use_gradient_checkpointing = True

        # Load models
        model_configs = self.parse_model_configs(model_paths, model_id_with_origin_paths, fp8_models=fp8_models, offload_models=offload_models, device=device)
        tokenizer_config = ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", origin_file_pattern="google/umt5-xxl/") if tokenizer_path is None else ModelConfig(tokenizer_path)
        audio_processor_config = ModelConfig(model_id="Wan-AI/Wan2.2-S2V-14B", origin_file_pattern="wav2vec2-large-xlsr-53-english/") if audio_processor_path is None else ModelConfig(audio_processor_path)
        self.pipe = WanVideoPipeline.from_pretrained(torch_dtype=torch.bfloat16, device=device, model_configs=model_configs, tokenizer_config=tokenizer_config, audio_processor_config=audio_processor_config)

        # Reference image: an independent patch embedding module, init. from dit.patch_emb
        if use_ref_patch_embedding and self.pipe.dit is not None and not hasattr(self.pipe.dit, 'ref_patch_embedding') and "data_process" not in task:
            src = self.pipe.dit.patch_embedding
            self.pipe.dit.ref_patch_embedding = torch.nn.Conv3d(
                self.pipe.dit.in_dim, self.pipe.dit.dim,
                kernel_size=tuple(self.pipe.dit.patch_size),
                stride=tuple(self.pipe.dit.patch_size),
            ).to(dtype=torch.bfloat16)

            from transformers.integrations import is_deepspeed_zero3_enabled
            ref = self.pipe.dit.ref_patch_embedding
            if is_deepspeed_zero3_enabled():
                import deepspeed
                import torch.distributed as dist
                gather = [src.weight, src.bias]
                if hasattr(ref.weight, "ds_id"):
                    gather.extend([ref.weight, ref.bias])
                with deepspeed.zero.GatheredParameters(gather, modifier_rank=0):
                    if (not dist.is_initialized()) or dist.get_rank() == 0:
                        with torch.no_grad():
                            ref.weight.copy_(src.weight.data)
                            ref.bias.copy_(src.bias.data)
            else:
                with torch.no_grad():
                    self.pipe.dit.ref_patch_embedding.weight.copy_(src.weight.data)
                    self.pipe.dit.ref_patch_embedding.bias.copy_(src.bias.data)

        # Inpainting: extend patch_embedding to accept [noise | mask | source] channels.
        if use_inpaint_concat and self.pipe.dit is not None and "data_process" not in task:
            old_pe = self.pipe.dit.patch_embedding
            # ZeRO-3 shards weights into a flat 1D buffer per process; ds_shape preserves the full logical shape
            weight_shape = old_pe.weight.ds_shape if hasattr(old_pe.weight, "ds_shape") else old_pe.weight.shape
            noise_channels = weight_shape[1]  # 16 for T2V, 48 for TI2V

            if noise_channels == 36: # I2V
                # This is by default true, but just to enforce
                self.pipe.dit.require_vae_embedding = True
            else:
                mask_channels = 4
                new_in_dim = noise_channels * 2 + mask_channels # noise + mask + source

                self.pipe.dit.patch_embedding = torch.nn.Conv3d(
                    new_in_dim, self.pipe.dit.dim,
                    kernel_size=tuple(self.pipe.dit.patch_size),
                    stride=tuple(self.pipe.dit.patch_size)
                ).to(dtype=torch.bfloat16)
                # Gather full tensors before copying — under ZeRO-3 weight/bias are local 1D shards
                from transformers.integrations import is_deepspeed_zero3_enabled
                if is_deepspeed_zero3_enabled():
                    import deepspeed
                    with deepspeed.zero.GatheredParameters([old_pe.weight, old_pe.bias], modifier_rank=None):
                        old_weight = old_pe.weight.data.clone()
                        old_bias = old_pe.bias.data.clone()
                else:
                    old_weight = old_pe.weight.data
                    old_bias = old_pe.bias.data
                with torch.no_grad():
                    self.pipe.dit.patch_embedding.weight[:, :noise_channels] = old_weight
                    self.pipe.dit.patch_embedding.weight[:, noise_channels:] = 0   # zero-init new channels
                    self.pipe.dit.patch_embedding.bias.copy_(old_bias)
                self.pipe.dit.in_dim = new_in_dim

        self.pipe = self.split_pipeline_units(task, self.pipe, trainable_models, lora_base_model)

        # Training mode
        self.switch_pipe_to_training_mode(
            self.pipe, trainable_models,
            lora_base_model, lora_target_modules, lora_rank, lora_checkpoint,
            preset_lora_path, preset_lora_model,
            task=task,
        )

        # Unfreeze ref_conv and img_emb after switch_pipe_to_training_mode freezes everything
        if use_ref_patch_embedding and self.pipe.dit is not None and hasattr(self.pipe.dit, 'ref_patch_embedding'):
            self.pipe.dit.ref_patch_embedding.train()
            self.pipe.dit.ref_patch_embedding.requires_grad_(True)
        if use_inpaint_concat and self.pipe.dit is not None:
            self.pipe.dit.patch_embedding.train()
            self.pipe.dit.patch_embedding.requires_grad_(True)

        self.print_trainable_summary()
        self.print_active_components()
        self._first_step_monitored = False

        # Store other configs
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.use_gradient_checkpointing_offload = use_gradient_checkpointing_offload
        self.extra_inputs = extra_inputs.split(",") if extra_inputs is not None else []
        self.fp8_models = fp8_models
        self.task = task
        self.bg_loss_weight = bg_loss_weight
        self.perceptual_loss_weight = perceptual_loss_weight
        self.perceptual_loss_max_t = perceptual_loss_max_t
        self.perceptual_loss_n_frames = perceptual_loss_n_frames
        self.task_to_loss = {
            "sft:data_process": lambda pipe, *args: args,
            "direct_distill:data_process": lambda pipe, *args: args,
            "sft": lambda pipe, inputs_shared, inputs_posi, inputs_nega: FlowMatchSFTLoss(pipe, **inputs_shared, **inputs_posi),
            "sft:train": lambda pipe, inputs_shared, inputs_posi, inputs_nega: FlowMatchSFTLoss(pipe, **inputs_shared, **inputs_posi),
            "direct_distill": lambda pipe, inputs_shared, inputs_posi, inputs_nega: DirectDistillLoss(pipe, **inputs_shared, **inputs_posi),
            "direct_distill:train": lambda pipe, inputs_shared, inputs_posi, inputs_nega: DirectDistillLoss(pipe, **inputs_shared, **inputs_posi),
        }
        self.max_timestep_boundary = max_timestep_boundary
        self.min_timestep_boundary = min_timestep_boundary
        
    def print_trainable_summary(self):
        groups = OrderedDict()
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if "lora_" in name:
                group = "LoRA"
            else:
                # Use the first two dot-separated parts after "pipe." as the group name
                # e.g. "pipe.dit.ref_conv.weight" -> "dit.ref_conv"
                parts = name.replace("pipe.", "", 1).split(".")
                group = ".".join(parts[:2]) if len(parts) >= 2 else parts[0]
            if group not in groups:
                groups[group] = 0
            groups[group] += param.ds_numel if hasattr(param, 'ds_numel') else param.numel()

        total = sum(groups.values())
        print("=" * 60)
        print("Trainable Parameters Summary")
        print("-" * 60)
        for group, count in groups.items():
            print(f"  {group:<30s} {count:>12,}")
        print("-" * 60)
        print(f"  {'Total':<30s} {total:>12,}")
        print("=" * 60)

    def print_active_components(self):
        print("=" * 60)
        print("Active Components (static analysis)")
        print("-" * 60)

        # Loaded models
        print("  Loaded Models:")
        for name in ["dit", "vae", "text_encoder", "image_encoder",
                      "vace", "motion_controller", "audio_encoder",
                      "animate_adapter", "vap"]:
            model = getattr(self.pipe, name, None)
            if model is not None:
                print(f"    {name}")

        # DiT configuration
        if self.pipe.dit is not None:
            print("  DiT Configuration:")
            print(f"    in_dim={self.pipe.dit.in_dim}  dim={self.pipe.dit.dim}")
            modules = []
            modules.append("inpaint concat")
            if hasattr(self.pipe.dit, 'ref_patch_embedding'):
                modules.append("ref_patch_embedding")
            if hasattr(self.pipe.dit, 'img_emb'):
                modules.append("img_emb")
            if self.pipe.dit.require_clip_embedding:
                modules.append("clip_embedding")
            if modules:
                print(f"    Active: {', '.join(modules)}")

        # Pipeline units
        print(f"  Pipeline Units: {len(self.pipe.units)} registered")
        print("  (unit activity will be confirmed on first training step)")
        print("=" * 60)

    def parse_extra_inputs(self, data, extra_inputs, inputs_shared):
        for extra_input in extra_inputs:
            if extra_input == "input_image":
                inputs_shared["input_image"] = data["video"][0]
            elif extra_input == "end_image":
                inputs_shared["end_image"] = data["video"][-1]
            elif extra_input == "reference_image" or extra_input == "vace_reference_image":
                inputs_shared[extra_input] = data[extra_input][0]
            elif extra_input == "reference_mask":
                inputs_shared["reference_mask"] = data["reference_mask"][0]
            elif extra_input == "inpaint_mask":
                inputs_shared["inpaint_mask"] = data["mask"]
            else:
                inputs_shared[extra_input] = data[extra_input]
        return inputs_shared
    
    def get_pipeline_inputs(self, data):
        inputs_posi = {"prompt": data["prompt"]}
        inputs_nega = {}
        inputs_shared = {
            # Assume you are using this pipeline for inference,
            # please fill in the input parameters.
            "input_video": data["video"],
            "height": data["video"][0].size[1],
            "width": data["video"][0].size[0],
            "num_frames": len(data["video"]),
            # Please do not modify the following parameters
            # unless you clearly know what this will cause.
            "cfg_scale": 1,
            "tiled": False,
            "rand_device": self.pipe.device,
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
            "use_gradient_checkpointing_offload": self.use_gradient_checkpointing_offload,
            "cfg_merge": False,
            "vace_scale": 1,
            "max_timestep_boundary": self.max_timestep_boundary,
            "min_timestep_boundary": self.min_timestep_boundary,
        }
        inputs_shared = self.parse_extra_inputs(data, self.extra_inputs, inputs_shared)
        if self.bg_loss_weight != 1.0:
            inputs_shared["bg_loss_weight"] = self.bg_loss_weight
        if self.perceptual_loss_weight > 0.0:
            inputs_shared["perceptual_loss_weight"] = self.perceptual_loss_weight
            inputs_shared["perceptual_loss_max_t"] = self.perceptual_loss_max_t
            inputs_shared["perceptual_loss_n_frames"] = self.perceptual_loss_n_frames
        return inputs_shared, inputs_posi, inputs_nega
    
    def forward(self, data, inputs=None):
        if inputs is None: inputs = self.get_pipeline_inputs(data)
        inputs = self.transfer_data_to_device(inputs, self.pipe.device, self.pipe.torch_dtype)
        inputs[0]["use_gradient_checkpointing"] = self.use_gradient_checkpointing                                                                                                                                                                 
        inputs[0]["use_gradient_checkpointing_offload"] = self.use_gradient_checkpointing_offload

        monitor = not self._first_step_monitored
        if monitor:
            self._first_step_monitored = True
            print("=" * 60)
            print("Pipeline Unit Activity (first training step)")
            print("-" * 60)

        for unit in self.pipe.units:
            if monitor:
                before = set(inputs[0].keys()) | set(inputs[1].keys()) | set(inputs[2].keys())
            inputs = self.pipe.unit_runner(unit, self.pipe, *inputs)
            if monitor:
                after = set(inputs[0].keys()) | set(inputs[1].keys()) | set(inputs[2].keys())
                after_not_none = set(k for k in after if inputs[0].get(k) is not None \
                        or inputs[1].get(k) is not None or inputs[2].get(k) is not None)
                new_keys = (after & after_not_none) - before
                name = unit.__class__.__name__.replace("WanVideoUnit_", "")
                if new_keys:
                    print(f"  [ACTIVE]  {name:<30s} -> {', '.join(sorted(new_keys))}")
                else:
                    print(f"  [skip]    {name}")

        if monitor:
            print("=" * 60)

        loss = self.task_to_loss[self.task](self.pipe, *inputs)
        return loss


def wan_parser():
    parser = argparse.ArgumentParser(description="Simple example of a training script.")
    parser = add_general_config(parser)
    parser = add_video_size_config(parser)
    parser.add_argument("--tokenizer_path", type=str, default=None, help="Path to tokenizer.")
    parser.add_argument("--audio_processor_path", type=str, default=None, help="Path to the audio processor. If provided, the processor will be used for Wan2.2-S2V model.")
    parser.add_argument("--max_timestep_boundary", type=float, default=1.0, help="Max timestep boundary (for mixed models, e.g., Wan-AI/Wan2.2-I2V-A14B).")
    parser.add_argument("--min_timestep_boundary", type=float, default=0.0, help="Min timestep boundary (for mixed models, e.g., Wan-AI/Wan2.2-I2V-A14B).")
    parser.add_argument("--initialize_model_on_cpu", default=False, action="store_true", help="Whether to initialize models on CPU.")
    parser.add_argument("--use_ref_patch_embedding", default=False, action="store_true", help="Add an independent patch_emb for VAE-based reference conditioning via self-attention.")
    parser.add_argument("--use_inpaint_concat", default=False, action="store_true", help="Extend patch_embedding for inpainting: concat source video latents + mask with noise (in_dim 16->33).")
    parser.add_argument("--bg_loss_weight", type=float, default=1.0, help="Loss multiplier for unmasked (background) regions. >1 enforces stronger source-video consistency. 1.0 = standard uniform loss.")
    parser.add_argument("--perceptual_loss_weight", type=float, default=0.0, help="Weight of pixel-space masked-L1 perceptual loss (0.0 disables). Decodes a small subset of frames through the VAE and compares to a no-grad decode of input_latents inside the inpaint mask region.")
    parser.add_argument("--perceptual_loss_max_t", type=float, default=0.5, help="Only apply the perceptual loss when the sampled flow-matching sigma is <= this threshold; at high noise the x0 reconstruction is too unreliable to give useful pixel-space signal.")
    parser.add_argument("--perceptual_loss_n_frames", type=int, default=1, help="Number of latent frames to decode for the perceptual loss per training step (each Wan-VAE latent frame expands to several RGB frames).")
    return parser


if __name__ == "__main__":
    parser = wan_parser()
    args = parser.parse_args()
    accelerator = accelerate.Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        kwargs_handlers=[accelerate.DistributedDataParallelKwargs(find_unused_parameters=args.find_unused_parameters)],
        log_with=args.tracker,
        project_dir=args.logging_dir,
    )
    dataset = UnifiedDataset(
        base_path=args.dataset_base_path,
        metadata_path=args.dataset_metadata_path,
        repeat=args.dataset_repeat,
        data_file_keys=args.data_file_keys.split(","),
        main_data_operator=UnifiedDataset.default_video_operator(
            base_path=args.dataset_base_path,
            max_pixels=args.max_pixels,
            height=args.height,
            width=args.width,
            height_division_factor=16,
            width_division_factor=16,
            num_frames=args.num_frames,
            time_division_factor=4,
            time_division_remainder=1,
        ),
        special_operator_map={
            "animate_face_video": ToAbsolutePath(args.dataset_base_path) >> LoadVideo(args.num_frames, 4, 1, frame_processor=ImageCropAndResize(512, 512, None, 16, 16)),
            "input_audio": ToAbsolutePath(args.dataset_base_path) >> LoadAudio(sr=16000),
        }
    )
    model = WanTrainingModule(
        model_paths=args.model_paths,
        model_id_with_origin_paths=args.model_id_with_origin_paths,
        tokenizer_path=args.tokenizer_path,
        audio_processor_path=args.audio_processor_path,
        trainable_models=args.trainable_models,
        lora_base_model=args.lora_base_model,
        lora_target_modules=args.lora_target_modules,
        lora_rank=args.lora_rank,
        lora_checkpoint=args.lora_checkpoint,
        preset_lora_path=args.preset_lora_path,
        preset_lora_model=args.preset_lora_model,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        extra_inputs=args.extra_inputs,
        fp8_models=args.fp8_models,
        offload_models=args.offload_models,
        task=args.task,
        device="cpu" if args.initialize_model_on_cpu else accelerator.device,
        max_timestep_boundary=args.max_timestep_boundary,
        min_timestep_boundary=args.min_timestep_boundary,
        use_ref_patch_embedding=args.use_ref_patch_embedding,
        use_inpaint_concat=args.use_inpaint_concat,
        bg_loss_weight=args.bg_loss_weight,
        perceptual_loss_weight=args.perceptual_loss_weight,
        perceptual_loss_max_t=args.perceptual_loss_max_t,
        perceptual_loss_n_frames=args.perceptual_loss_n_frames,
    )
    model_logger = ModelLogger(
        args.output_path,
        remove_prefix_in_ckpt=args.remove_prefix_in_ckpt,
    )
    launcher_map = {
        "sft:data_process": launch_data_process_task,
        "direct_distill:data_process": launch_data_process_task,
        "sft": launch_training_task,
        "sft:train": launch_training_task,
        "direct_distill": launch_training_task,
        "direct_distill:train": launch_training_task,
    }
    launcher_map[args.task](accelerator, dataset, model, model_logger, args=args)
