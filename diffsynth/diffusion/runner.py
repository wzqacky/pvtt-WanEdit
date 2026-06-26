import os, torch
from tqdm import tqdm
from accelerate import Accelerator
from .training_module import DiffusionTrainingModule
from .logger import ModelLogger


def launch_training_task(
    accelerator: Accelerator,
    dataset: torch.utils.data.Dataset,
    model: DiffusionTrainingModule,
    model_logger: ModelLogger,
    learning_rate: float = 1e-5,
    weight_decay: float = 1e-2,
    num_workers: int = 1,
    save_steps: int = None,
    num_epochs: int = 1,
    args = None,
):
    if args is not None:
        learning_rate = args.learning_rate
        weight_decay = args.weight_decay
        num_workers = args.dataset_num_workers
        save_steps = args.save_steps
        num_epochs = args.num_epochs

    log_steps = getattr(args, 'log_steps', 10) if args is not None else 10
    tracker_project_name = getattr(args, 'tracker_project_name', 'diffsynth-training') if args is not None else 'diffsynth-training'
    tracker_run_name = getattr(args, 'tracker_run_name', None) if args is not None else None
    has_tracker = getattr(args, 'tracker', None) is not None if args is not None else False

    optimizer = torch.optim.AdamW(model.trainable_modules(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer)
    dataloader = torch.utils.data.DataLoader(dataset, shuffle=True, collate_fn=lambda x: x[0], num_workers=num_workers)
    model.to(device=accelerator.device)
    model, optimizer, dataloader, scheduler = accelerator.prepare(model, optimizer, dataloader, scheduler)

    if has_tracker:
        tracker_config = {k: v for k, v in vars(args).items() if isinstance(v, (str, int, float, bool, type(None)))}
        init_kwargs = {}
        if tracker_run_name:
            init_kwargs["wandb"] = {"name": tracker_run_name}
        accelerator.init_trackers(
            project_name=tracker_project_name,
            config=tracker_config,
            init_kwargs=init_kwargs,
        )

    global_step = 0
    for epoch_id in range(num_epochs):
        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch_id}", disable=not accelerator.is_main_process)
        for data in progress_bar:
            with accelerator.accumulate(model):
                optimizer.zero_grad()
                if dataset.load_from_cache:
                    loss = model({}, inputs=data)
                else:
                    loss = model(data)
                accelerator.backward(loss)
                optimizer.step()
                model_logger.on_step_end(accelerator, model, save_steps, loss=loss)

                if accelerator.sync_gradients:
                    scheduler.step()
                    del data
                    torch.cuda.empty_cache()

                global_step += 1
                loss_value = loss.detach().item()
                progress_bar.set_postfix(loss=f"{loss_value:.4f}")
                if has_tracker and global_step % log_steps == 0:
                    log_dict = {"loss": loss_value, "epoch": epoch_id, "lr": scheduler.get_last_lr()[0]}
                    dit = accelerator.unwrap_model(model).pipe.dit
                    if hasattr(dit, "patch_embedding") and dit.patch_embedding.weight.grad is not None:
                        grad = dit.patch_embedding.weight.grad.float()
                        noise_ch = (grad.shape[1] - 1) // 2 # (noise, source, mask) = ch + ch + 1
                        log_dict["grad/pe_pretrained"] = grad[:, :noise_ch].norm().item()
                        log_dict["grad/pe_new"]     = grad[:, noise_ch:].norm().item()
                    accelerator.log(log_dict, step=global_step)

        if save_steps is None:
            model_logger.on_epoch_end(accelerator, model, epoch_id)

    model_logger.on_training_end(accelerator, model, save_steps)
    if has_tracker:
        accelerator.end_training()


def launch_data_process_task(
    accelerator: Accelerator,
    dataset: torch.utils.data.Dataset,
    model: DiffusionTrainingModule,
    model_logger: ModelLogger,
    num_workers: int = 8,
    args = None,
):
    if args is not None:
        num_workers = args.dataset_num_workers
        
    dataloader = torch.utils.data.DataLoader(dataset, shuffle=False, collate_fn=lambda x: x[0], num_workers=num_workers)
    model.to(device=accelerator.device)
    model, dataloader = accelerator.prepare(model, dataloader)
    
    for data_id, data in enumerate(tqdm(dataloader)):
        with accelerator.accumulate(model):
            with torch.no_grad():
                folder = os.path.join(model_logger.output_path, str(accelerator.process_index))
                os.makedirs(folder, exist_ok=True)
                save_path = os.path.join(model_logger.output_path, str(accelerator.process_index), f"{data_id}.pth")
                data = model(data)
                torch.save(data, save_path)
