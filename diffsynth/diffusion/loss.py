from .base_pipeline import BasePipeline
import torch
import torch.nn.functional as F


def _masked_pixel_perceptual_loss(pipe, x0_pred, input_latents, mask_pix,
                                  n_frames: int, sigma_val: float, max_sigma: float):
    """Pixel-space masked L1 between VAE-decoded x0_pred and decoded GT.
    Returns a scalar tensor (or None if skipped).

    Designed to be safe under DeepSpeed ZeRO-3:
    - VAE is frozen (requires_grad=False) so its params are typically not partitioned
      by ZeRO. If they are (have ds_id), we wrap decode in GatheredParameters.
    - Decode dtype matches the VAE's parameter dtype.
    """
    if sigma_val > max_sigma:
        return None

    T_lat = x0_pred.shape[2]
    if T_lat == 0:
        return None
    K = min(int(n_frames), T_lat)
    # Random subset of latent frames; sorted for caching friendliness
    perm = torch.randperm(T_lat, device=x0_pred.device)[:K].sort().values
    idx = perm.tolist()

    x0_sub = x0_pred[:, :, idx]  # grad path
    gt_sub = input_latents[:, :, idx]  # no-grad path

    # VAE may be VRAM-managed and currently offloaded (e.g. with --offload_models).
    # Onload it without disturbing other components — calling
    # pipe.load_models_to_device(("vae",)) would offload the DiT, which we must not do.
    vae = pipe.vae
    if getattr(pipe, "vram_management_enabled", False):
        if hasattr(vae, "vram_management_enabled") and vae.vram_management_enabled:
            if hasattr(vae, "onload"):
                vae.onload()
            else:
                for module in vae.modules():
                    if hasattr(module, "onload"):
                        module.onload()

    # After onload, params should be available. Fall back to pipe defaults if not.
    try:
        first_p = next(vae.model.parameters())
        vae_dtype, vae_device = first_p.dtype, first_p.device
    except StopIteration:
        vae_dtype = getattr(pipe, "torch_dtype", x0_pred.dtype)
        vae_device = getattr(pipe, "device", x0_pred.device)

    x0_sub_v = x0_sub.to(dtype=vae_dtype, device=vae_device)
    gt_sub_v = gt_sub.to(dtype=vae_dtype, device=vae_device)

    # ZeRO-3 awareness: gather VAE params only if actually sharded. VAE is frozen
    # (requires_grad=False) so under standard ZeRO-3 it isn't partitioned, but the
    # check is cheap and safe.
    needs_gather = False
    for p in vae.parameters():
        if hasattr(p, "ds_id"):
            status = getattr(p, "ds_status", None)
            if status is None or getattr(status, "value", 1) != 1:
                needs_gather = True
                break

    # DeepSpeed ZeRO-3 registers forward/backward hooks on ALL submodules of the
    # wrapped trainer — including the frozen VAE — and its post-backward AutogradFn
    # touches `module.ds_grads_remaining`. On some DS versions that attribute is
    # only initialised for trainable modules, so VAE submodules raise
    # AttributeError on the first decode under autograd. Seed it once.
    for _m in vae.model.modules():
        if not hasattr(_m, "ds_grads_remaining"):
            _m.ds_grads_remaining = 0

    def _decode(z, requires_grad: bool):
        if requires_grad:
            out = vae.model.decode(z, vae.scale)
        else:
            with torch.no_grad():
                out = vae.model.decode(z, vae.scale)
        return out.clamp(-1, 1)  # out-of-place; preserves grad

    if needs_gather:
        import deepspeed
        with deepspeed.zero.GatheredParameters(list(vae.parameters()), modifier_rank=None):
            pred_rgb = _decode(x0_sub_v, requires_grad=True)
            gt_rgb = _decode(gt_sub_v, requires_grad=False)
    else:
        pred_rgb = _decode(x0_sub_v, requires_grad=True)
        gt_rgb = _decode(gt_sub_v, requires_grad=False)

    # pred_rgb / gt_rgb: (1, 3, T_rgb, H, W). Wan VAE expands K latent frames to
    # T_rgb RGB frames (typically 1 + (K-1)*4 for K starting at the first latent).
    Tp, Hp, Wp = pred_rgb.shape[2], pred_rgb.shape[3], pred_rgb.shape[4]

    if Tp != K:
        if Tp % K == 0:
            mask_pix = mask_pix.repeat_interleave(Tp // K, dim=2)
        else:
            mask_pix = F.interpolate(
                mask_pix, size=(Tp, Hp, Wp), mode="nearest"
            )

    diff = (pred_rgb.float() - gt_rgb.float()).abs()
    denom = mask_pix.sum() * diff.shape[1] + 1e-6
    return (diff * mask_pix).sum() / denom


def FlowMatchSFTLoss(pipe: BasePipeline, **inputs):
    max_timestep_boundary = int(inputs.get("max_timestep_boundary", 1) * len(pipe.scheduler.timesteps))
    min_timestep_boundary = int(inputs.get("min_timestep_boundary", 0) * len(pipe.scheduler.timesteps))

    timestep_id = torch.randint(min_timestep_boundary, max_timestep_boundary, (1,))
    # Rank-uniform timestep: broadcast rank 0's draw so every rank takes the same
    # code path. Without this, rank-divergent sigma → rank-divergent perc-loss
    # branch → mismatched DS autograd graphs → NCCL desync at backward.
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        timestep_id = timestep_id.to(pipe.device)
        torch.distributed.broadcast(timestep_id, src=0)
        timestep_id = timestep_id.cpu()
    timestep = pipe.scheduler.timesteps[timestep_id].to(dtype=pipe.torch_dtype, device=pipe.device)
    
    noise = torch.randn_like(inputs["input_latents"])
    inputs["latents"] = pipe.scheduler.add_noise(inputs["input_latents"], noise, timestep)
    training_target = pipe.scheduler.training_target(inputs["input_latents"], noise, timestep)
    
    if "first_frame_latents" in inputs:
        inputs["latents"][:, :, 0:1] = inputs["first_frame_latents"]

    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
    noise_pred = pipe.model_fn(**models, **inputs, timestep=timestep)

    # Background-consistency weighted loss
    # bg_loss_weight > 1 puts extra weighting on unmasked (background) regions,
    # fighting the I2V prior that would otherwise let the model ignore them.
    # weight = bg_loss_weight where mask = 0 (background — must match source)
    # weight = 1.0 where mask = 1 (product region — inpaint freely)
    # The mask is channel[16:16+4] of y (set by WanVideoUnit_InpaintConcat).
    bg_loss_weight = float(inputs.get("bg_loss_weight", 1.0))
    y = inputs.get("y")
    if bg_loss_weight != 1.0 and y is not None:
        noise_ch = inputs["input_latents"].shape[1]
        mask = y[:, noise_ch:noise_ch+4].float()
        if "first_frame_latents" in inputs:
            mask = mask[:, :, 1:]
        # clamp to [0,1] in case of mild float drift after interpolation
        mask = mask.clamp(0.0, 1.0)
        weight = 1.0 + (bg_loss_weight - 1.0) * (1.0 - mask)
        loss = (weight * (noise_pred.float() - training_target.float()) ** 2).mean()
    else:
        loss = torch.nn.functional.mse_loss(noise_pred.float(), training_target.float())

    loss = loss * pipe.scheduler.training_weight(timestep)

    # Perceptual masked-L1 loss in pixel space (optional auxiliary signal).
    # Reconstructs x0_pred from velocity prediction (Wan flow-matching closed form):
    #     latents = (1 - sigma) * x0 + sigma * noise
    #     pred ≈ noise - x0  ⇒  x0_pred = latents - sigma * pred
    # Decodes a small subset of frames through the (frozen) VAE and compares to a
    # no-grad decode of input_latents, weighted by the inpaint mask.
    perc_w = float(inputs.get("perceptual_loss_weight", 0.0))
    if perc_w > 0.0 and y is not None:
        # Resolve sigma for the sampled timestep
        ts_cpu = timestep.detach().to("cpu") if isinstance(timestep, torch.Tensor) else torch.tensor(timestep)
        ts_id = torch.argmin((pipe.scheduler.timesteps - ts_cpu).abs())
        sigma = pipe.scheduler.sigmas[ts_id].to(dtype=noise_pred.dtype, device=noise_pred.device)

        x0_pred = (inputs["latents"] - sigma * noise_pred)
        input_latents_for_perc = inputs["input_latents"]

        # Re-extract mask at latent res, mirroring the bg-loss pattern above
        mask_pix = pipe.preprocess_video(inputs.get("inpaint_mask"), min_value=0, max_value=1)
        mask_pix = mask_pix[:, :1]

        perc_loss = _masked_pixel_perceptual_loss(
            pipe,
            x0_pred=x0_pred,
            input_latents=input_latents_for_perc,
            mask_pix=mask_pix,
            n_frames=int(inputs.get("perceptual_loss_n_frames", 1)),
            sigma_val=float(sigma),
            max_sigma=float(inputs.get("perceptual_loss_max_t", 0.5)),
        )
        if perc_loss is not None:
            loss = loss + perc_w * perc_loss.to(loss.dtype)

    return loss


def DirectDistillLoss(pipe: BasePipeline, **inputs):
    pipe.scheduler.set_timesteps(inputs["num_inference_steps"])
    pipe.scheduler.training = True
    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
    for progress_id, timestep in enumerate(pipe.scheduler.timesteps):
        timestep = timestep.unsqueeze(0).to(dtype=pipe.torch_dtype, device=pipe.device)
        noise_pred = pipe.model_fn(**models, **inputs, timestep=timestep, progress_id=progress_id)
        inputs["latents"] = pipe.step(pipe.scheduler, progress_id=progress_id, noise_pred=noise_pred, **inputs)
    loss = torch.nn.functional.mse_loss(inputs["latents"].float(), inputs["input_latents"].float())
    return loss


class TrajectoryImitationLoss(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.initialized = False
    
    def initialize(self, device):
        import lpips # TODO: remove it
        self.loss_fn = lpips.LPIPS(net='alex').to(device)
        self.initialized = True

    def fetch_trajectory(self, pipe: BasePipeline, timesteps_student, inputs_shared, inputs_posi, inputs_nega, num_inference_steps, cfg_scale):
        trajectory = [inputs_shared["latents"].clone()]

        pipe.scheduler.set_timesteps(num_inference_steps, target_timesteps=timesteps_student)
        models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
        for progress_id, timestep in enumerate(pipe.scheduler.timesteps):
            timestep = timestep.unsqueeze(0).to(dtype=pipe.torch_dtype, device=pipe.device)
            noise_pred = pipe.cfg_guided_model_fn(
                pipe.model_fn, cfg_scale,
                inputs_shared, inputs_posi, inputs_nega,
                **models, timestep=timestep, progress_id=progress_id
            )
            inputs_shared["latents"] = pipe.step(pipe.scheduler, progress_id=progress_id, noise_pred=noise_pred.detach(), **inputs_shared)

            trajectory.append(inputs_shared["latents"].clone())
        return pipe.scheduler.timesteps, trajectory
    
    def align_trajectory(self, pipe: BasePipeline, timesteps_teacher, trajectory_teacher, inputs_shared, inputs_posi, inputs_nega, num_inference_steps, cfg_scale):
        loss = 0
        pipe.scheduler.set_timesteps(num_inference_steps, training=True)
        models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
        for progress_id, timestep in enumerate(pipe.scheduler.timesteps):
            timestep = timestep.unsqueeze(0).to(dtype=pipe.torch_dtype, device=pipe.device)

            progress_id_teacher = torch.argmin((timesteps_teacher - timestep).abs())
            inputs_shared["latents"] = trajectory_teacher[progress_id_teacher]

            noise_pred = pipe.cfg_guided_model_fn(
                pipe.model_fn, cfg_scale,
                inputs_shared, inputs_posi, inputs_nega,
                **models, timestep=timestep, progress_id=progress_id
            )

            sigma = pipe.scheduler.sigmas[progress_id]
            sigma_ = 0 if progress_id + 1 >= len(pipe.scheduler.timesteps) else pipe.scheduler.sigmas[progress_id + 1]
            if progress_id + 1 >= len(pipe.scheduler.timesteps):
                latents_ = trajectory_teacher[-1]
            else:
                progress_id_teacher = torch.argmin((timesteps_teacher - pipe.scheduler.timesteps[progress_id + 1]).abs())
                latents_ = trajectory_teacher[progress_id_teacher]
            
            target = (latents_ - inputs_shared["latents"]) / (sigma_ - sigma)
            loss = loss + torch.nn.functional.mse_loss(noise_pred.float(), target.float()) * pipe.scheduler.training_weight(timestep)
        return loss
    
    def compute_regularization(self, pipe: BasePipeline, trajectory_teacher, inputs_shared, inputs_posi, inputs_nega, num_inference_steps, cfg_scale):
        inputs_shared["latents"] = trajectory_teacher[0]
        pipe.scheduler.set_timesteps(num_inference_steps)
        models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
        for progress_id, timestep in enumerate(pipe.scheduler.timesteps):
            timestep = timestep.unsqueeze(0).to(dtype=pipe.torch_dtype, device=pipe.device)
            noise_pred = pipe.cfg_guided_model_fn(
                pipe.model_fn, cfg_scale,
                inputs_shared, inputs_posi, inputs_nega,
                **models, timestep=timestep, progress_id=progress_id
            )
            inputs_shared["latents"] = pipe.step(pipe.scheduler, progress_id=progress_id, noise_pred=noise_pred.detach(), **inputs_shared)

        image_pred = pipe.vae_decoder(inputs_shared["latents"])
        image_real = pipe.vae_decoder(trajectory_teacher[-1])
        loss = self.loss_fn(image_pred.float(), image_real.float())
        return loss

    def forward(self, pipe: BasePipeline, inputs_shared, inputs_posi, inputs_nega):
        if not self.initialized:
            self.initialize(pipe.device)
        with torch.no_grad():
            pipe.scheduler.set_timesteps(8)
            timesteps_teacher, trajectory_teacher = self.fetch_trajectory(inputs_shared["teacher"], pipe.scheduler.timesteps, inputs_shared, inputs_posi, inputs_nega, 50, 2)
            timesteps_teacher = timesteps_teacher.to(dtype=pipe.torch_dtype, device=pipe.device)
        loss_1 = self.align_trajectory(pipe, timesteps_teacher, trajectory_teacher, inputs_shared, inputs_posi, inputs_nega, 8, 1)
        loss_2 = self.compute_regularization(pipe, trajectory_teacher, inputs_shared, inputs_posi, inputs_nega, 8, 1)
        loss = loss_1 + loss_2
        return loss
