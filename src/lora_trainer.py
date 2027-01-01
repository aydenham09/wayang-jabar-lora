"""Modul training LoRA Stable Diffusion v1.5 untuk GPU lokal 8 GB VRAM (FP16)."""

from __future__ import annotations

import csv
import gc
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from diffusers import (
    AutoencoderKL,
    DDPMScheduler,
    DPMSolverMultistepScheduler,
    StableDiffusionPipeline,
    UNet2DConditionModel,
)
from diffusers.optimization import get_scheduler
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from transformers import CLIPTextModel, CLIPTokenizer


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_metadata_jsonl(path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class CachedLatentDataset(Dataset):
    """Menyimpan pre-cached VAE latent (normal + horizontal flip) dan token teks di RAM."""

    def __init__(
        self,
        latents_orig: list[torch.Tensor],
        latents_flip: list[torch.Tensor],
        input_ids: list[torch.Tensor],
        random_flip: bool = True,
    ) -> None:
        self.latents_orig = latents_orig
        self.latents_flip = latents_flip
        self.input_ids = input_ids
        self.random_flip = random_flip

    def __len__(self) -> int:
        return len(self.latents_orig)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        use_flip = self.random_flip and (random.random() < 0.5)
        latent = self.latents_flip[idx] if use_flip else self.latents_orig[idx]
        return {"latents": latent, "input_ids": self.input_ids[idx]}


def compute_snr(noise_scheduler: DDPMScheduler, timesteps: torch.Tensor) -> torch.Tensor:
    """Hitung Signal-to-Noise Ratio (SNR) untuk Min-SNR-gamma loss weighting."""
    alphas_cumprod = noise_scheduler.alphas_cumprod.to(device=timesteps.device, dtype=torch.float32)
    sqrt_alphas_cumprod = alphas_cumprod[timesteps] ** 0.5
    sqrt_one_minus_alphas_cumprod = (1.0 - alphas_cumprod[timesteps]) ** 0.5
    return (sqrt_alphas_cumprod / sqrt_one_minus_alphas_cumprod) ** 2


@torch.no_grad()
def precompute_latents(
    metadata_rows: list[dict[str, str]],
    processed_dir: Path,
    vae: AutoencoderKL,
    tokenizer: CLIPTokenizer,
    resolution: int,
    device: torch.device,
    weight_dtype: torch.dtype,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    """Encode semua gambar 512x512 (normal + flip) ke latent VAE sekali di awal untuk hemat VRAM."""
    img_transform = transforms.Compose(
        [
            transforms.Resize((resolution, resolution), interpolation=transforms.InterpolationMode.LANCZOS),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ]
    )

    latents_orig: list[torch.Tensor] = []
    latents_flip: list[torch.Tensor] = []
    input_ids_list: list[torch.Tensor] = []

    vae.to(device=device, dtype=weight_dtype)
    vae.eval()

    for row in metadata_rows:
        img = Image.open(processed_dir / row["file_name"]).convert("RGB")
        img_flip = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

        px = img_transform(img).unsqueeze(0).to(device=device, dtype=weight_dtype)
        px_flip = img_transform(img_flip).unsqueeze(0).to(device=device, dtype=weight_dtype)

        lat = vae.encode(px).latent_dist.sample() * vae.config.scaling_factor
        lat_f = vae.encode(px_flip).latent_dist.sample() * vae.config.scaling_factor

        latents_orig.append(lat.squeeze(0).cpu())
        latents_flip.append(lat_f.squeeze(0).cpu())

        toks = tokenizer(
            row["text"],
            max_length=tokenizer.model_max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).input_ids.squeeze(0)
        input_ids_list.append(toks)

    vae.to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return latents_orig, latents_flip, input_ids_list


@torch.no_grad()
def run_validation_snapshots(
    base_model_id: str,
    unet: UNet2DConditionModel,
    vae: AutoencoderKL,
    text_encoder: CLIPTextModel,
    tokenizer: CLIPTokenizer,
    prompts: list[str],
    negative_prompt: str,
    num_inference_steps: int,
    guidance_scale: float,
    seed: int,
    output_dir: Path,
    step: int,
    device: torch.device,
    weight_dtype: torch.dtype,
) -> list[Path]:
    """Generate 4 gambar validasi dengan seed tetap untuk melihat progres tiap 200 step."""
    unet.eval()
    vae.to(device=device, dtype=weight_dtype)

    scheduler = DPMSolverMultistepScheduler.from_pretrained(base_model_id, subfolder="scheduler")
    scheduler.config.use_karras_sigmas = True

    pipe = StableDiffusionPipeline(
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        unet=unet,
        scheduler=scheduler,
        safety_checker=None,
        feature_extractor=None,
        requires_safety_checker=False,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    if hasattr(pipe, "enable_attention_slicing"):
        pipe.enable_attention_slicing()
    if hasattr(pipe.vae, "enable_slicing"):
        pipe.vae.enable_slicing()

    step_dir = output_dir / f"step_{step:04d}"
    step_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    with torch.amp.autocast(device_type=device.type, dtype=weight_dtype, enabled=(device.type == "cuda")):
        for idx, prompt in enumerate(prompts):
            generator = torch.Generator(device=device).manual_seed(seed + idx)
            result = pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                width=512,
                height=512,
                generator=generator,
            )
            out_path = step_dir / f"prompt_{idx:02d}.png"
            result.images[0].save(out_path)
            saved_paths.append(out_path)

    del pipe
    vae.to("cpu")
    unet.train()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return saved_paths


def plot_training_loss(csv_path: Path, output_path: Path, title_suffix: str = "") -> Path:
    steps, raw_losses, ema_losses, lrs = [], [], [], []
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            steps.append(int(row["step"]))
            raw_losses.append(float(row["loss"]))
            ema_losses.append(float(row["ema_loss"]))
            lrs.append(float(row["lr"]))

    raw_arr = np.asarray(raw_losses, dtype=np.float64)
    win = min(80, max(10, len(raw_arr) // 8))
    rolling = np.convolve(raw_arr, np.ones(win) / win, mode="valid")
    rolling_steps = steps[win - 1 :]

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10.5, 6.4), dpi=160, gridspec_kw={"height_ratios": [3, 1]}, sharex=True
    )
    ax1.plot(steps, raw_losses, color="#BFDBFE", alpha=0.45, linewidth=0.9, label="Raw Step Loss")
    ax1.plot(steps, ema_losses, color="#DC2626", alpha=0.65, linewidth=1.5, label="EMA Loss (alpha=0.05)")
    ax1.plot(rolling_steps, rolling, color="#1E3A8A", linewidth=2.4, label=f"{win}-Step Rolling Mean")
    ax1.set_ylabel("Min-SNR Weighted MSE Loss")
    ax1.set_title(f"Kurva Training Loss LoRA SD v1.5 {title_suffix}".strip(), fontweight="bold")
    ax1.legend(loc="upper right")
    ax1.grid(alpha=0.25)

    ax2.plot(steps, lrs, color="#047857", linewidth=1.8, label="Learning Rate (Cosine + Warmup)")
    ax2.set_xlabel("Optimization Step")
    ax2.set_ylabel("LR")
    ax2.legend(loc="upper right")
    ax2.grid(alpha=0.25)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def build_progression_grid(
    validation_dir: Path,
    steps: list[int],
    prompt_labels: list[str],
    output_path: Path,
) -> Path:
    n_rows = len(prompt_labels)
    n_cols = len(steps)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 2.8, n_rows * 2.9), dpi=150)
    axes_arr = np.atleast_2d(axes)

    for r in range(n_rows):
        for c, st in enumerate(steps):
            ax = axes_arr[r, c]
            img_path = validation_dir / f"step_{st:04d}" / f"prompt_{r:02d}.png"
            if img_path.exists():
                ax.imshow(Image.open(img_path).convert("RGB"))
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title("Step 0\n(Base SD 1.5)" if st == 0 else f"Step {st}", fontsize=10, fontweight="bold")
            if c == 0:
                ax.set_ylabel(prompt_labels[r], fontsize=9, fontweight="bold")

    fig.suptitle("Progres Visual Fine-Tuning LoRA — Wayang Golek Jawa Barat (Seed Identik)", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def train_sd15_lora(cfg: dict[str, Any], project_root: Path) -> dict[str, Any]:
    """Jalankan fine-tuning LoRA SD v1.5 dan simpan bobot .safetensors, log CSV, serta plot."""
    seed = int(cfg["project"]["seed"])
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = (cfg["training"]["mixed_precision"] == "fp16") and (device.type == "cuda")
    weight_dtype = torch.float16 if use_fp16 else torch.float32

    base_model_id = cfg["project"]["base_model_id"]
    processed_dir = project_root / cfg["dataset"]["processed_dir"]
    metadata_jsonl = project_root / cfg["dataset"]["metadata_jsonl"]
    lora_out_dir = project_root / cfg["outputs"]["lora_dir"]
    logs_dir = project_root / cfg["outputs"]["logs_dir"]
    plots_dir = project_root / cfg["outputs"]["plots_dir"]
    val_dir = project_root / cfg["outputs"]["validation_dir"]

    for d in (lora_out_dir, logs_dir, plots_dir, val_dir):
        d.mkdir(parents=True, exist_ok=True)

    metadata_rows = load_metadata_jsonl(metadata_jsonl)
    if not metadata_rows:
        raise ValueError(f"Dataset kosong di {metadata_jsonl}")

    print(f"[INFO] Device: {device} | Precision: {cfg['training']['mixed_precision']} | Dataset: {len(metadata_rows)} gambar", flush=True)
    print(f"[INFO] Memuat komponen dasar {base_model_id}...", flush=True)

    tokenizer = CLIPTokenizer.from_pretrained(base_model_id, subfolder="tokenizer")
    noise_scheduler = DDPMScheduler.from_pretrained(base_model_id, subfolder="scheduler")
    text_encoder = CLIPTextModel.from_pretrained(base_model_id, subfolder="text_encoder", dtype=weight_dtype)
    vae = AutoencoderKL.from_pretrained(base_model_id, subfolder="vae", dtype=weight_dtype)
    unet = UNet2DConditionModel.from_pretrained(base_model_id, subfolder="unet", dtype=weight_dtype)

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    unet.requires_grad_(False)

    print("[INFO] Pre-caching latent VAE (normal + horizontal flip) ke CPU...", flush=True)
    latents_orig, latents_flip, input_ids = precompute_latents(
        metadata_rows=metadata_rows,
        processed_dir=processed_dir,
        vae=vae,
        tokenizer=tokenizer,
        resolution=int(cfg["dataset"]["resolution"]),
        device=device,
        weight_dtype=weight_dtype,
    )

    text_encoder.to(device=device, dtype=weight_dtype)
    text_encoder.eval()
    unet.to(device=device, dtype=weight_dtype)

    val_prompts = list(cfg["validation"]["prompts"])
    val_steps_recorded: list[int] = [0]
    print("[INFO] Generate snapshot validasi Step 0 (Base SD v1.5)...", flush=True)
    run_validation_snapshots(
        base_model_id=base_model_id,
        unet=unet,
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        prompts=val_prompts,
        negative_prompt=cfg["validation"]["negative_prompt"],
        num_inference_steps=int(cfg["validation"]["num_inference_steps"]),
        guidance_scale=float(cfg["validation"]["guidance_scale"]),
        seed=int(cfg["validation"]["seed"]),
        output_dir=val_dir,
        step=0,
        device=device,
        weight_dtype=weight_dtype,
    )

    lora_cfg = LoraConfig(
        r=int(cfg["lora"]["rank"]),
        lora_alpha=int(cfg["lora"]["alpha"]),
        lora_dropout=float(cfg["lora"]["dropout"]),
        init_lora_weights="gaussian",
        target_modules=list(cfg["lora"]["target_modules"]),
    )
    unet.add_adapter(lora_cfg)

    trainable_params = []
    total_params = 0
    for param in unet.parameters():
        total_params += param.numel()
        if param.requires_grad:
            param.data = param.data.to(torch.float32)
            trainable_params.append(param)

    trainable_count = sum(p.numel() for p in trainable_params)
    trainable_pct = 100.0 * trainable_count / total_params
    print(f"[INFO] Total U-Net: {total_params:,} | Trainable LoRA: {trainable_count:,} ({trainable_pct:.3f}%)", flush=True)

    if cfg["training"]["gradient_checkpointing"]:
        unet.enable_gradient_checkpointing()

    dataset = CachedLatentDataset(
        latents_orig=latents_orig,
        latents_flip=latents_flip,
        input_ids=input_ids,
        random_flip=bool(cfg["dataset"]["random_flip"]),
    )
    dataloader = DataLoader(dataset, batch_size=int(cfg["training"]["train_batch_size"]), shuffle=True)

    max_train_steps = int(cfg["training"]["max_train_steps"])
    grad_accum = int(cfg["training"]["gradient_accumulation_steps"])
    lr = float(cfg["training"]["learning_rate"])
    snr_gamma = float(cfg["training"].get("snr_gamma", 0.0))
    noise_offset = float(cfg["training"].get("noise_offset", 0.0))
    val_every = int(cfg["training"]["validation_every_steps"])

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=lr,
        betas=(float(cfg["training"]["adam_beta1"]), float(cfg["training"]["adam_beta2"])),
        weight_decay=float(cfg["training"]["adam_weight_decay"]),
        eps=float(cfg["training"]["adam_epsilon"]),
    )
    lr_scheduler = get_scheduler(
        name=cfg["training"]["lr_scheduler"],
        optimizer=optimizer,
        num_warmup_steps=int(cfg["training"]["lr_warmup_steps"]),
        num_training_steps=max_train_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    run_tag = lora_out_dir.name
    csv_log_path = logs_dir / f"training_log_{run_tag}.csv"
    csv_file = csv_log_path.open("w", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["step", "epoch", "loss", "ema_loss", "lr", "peak_vram_mb", "elapsed_sec"])

    global_step = 0
    epoch = 0
    ema_loss: float | None = None
    start_time = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    unet.train()
    optimizer.zero_grad(set_to_none=True)
    accum_loss = 0.0
    micro_step = 0

    print(f"[INFO] Mulai training LoRA {max_train_steps} step (grad_accum={grad_accum})...", flush=True)
    while global_step < max_train_steps:
        epoch += 1
        for batch in dataloader:
            latents = batch["latents"].to(device=device, dtype=weight_dtype)
            ids = batch["input_ids"].to(device=device)

            noise = torch.randn_like(latents)
            if noise_offset > 0.0:
                noise = noise + noise_offset * torch.randn(
                    (latents.shape[0], latents.shape[1], 1, 1), device=device, dtype=weight_dtype
                )

            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (latents.shape[0],), device=device).long()
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

            with torch.no_grad():
                encoder_hidden_states = text_encoder(ids)[0]

            with torch.amp.autocast(device_type=device.type, dtype=weight_dtype, enabled=use_fp16):
                model_pred = unet(noisy_latents, timesteps, encoder_hidden_states).sample
                if snr_gamma > 0.0:
                    snr = compute_snr(noise_scheduler, timesteps)
                    weights = torch.stack([snr, snr_gamma * torch.ones_like(timesteps)], dim=1).min(dim=1)[0] / snr
                    loss_per = F.mse_loss(model_pred.float(), noise.float(), reduction="none")
                    loss = (loss_per.mean(dim=list(range(1, len(loss_per.shape)))) * weights).mean()
                else:
                    loss = F.mse_loss(model_pred.float(), noise.float(), reduction="mean")

            scaler.scale(loss / grad_accum).backward()
            accum_loss += float(loss.detach().item())
            micro_step += 1

            if micro_step % grad_accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, float(cfg["training"]["max_grad_norm"]))
                scaler.step(optimizer)
                scaler.update()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=True)

                global_step += 1
                step_loss = accum_loss / grad_accum
                accum_loss = 0.0
                ema_loss = step_loss if ema_loss is None else (0.95 * ema_loss + 0.05 * step_loss)
                current_lr = lr_scheduler.get_last_lr()[0]
                peak_vram = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0
                elapsed = time.perf_counter() - start_time

                csv_writer.writerow(
                    [global_step, epoch, f"{step_loss:.6f}", f"{ema_loss:.6f}", f"{current_lr:.8e}", f"{peak_vram:.1f}", f"{elapsed:.2f}"]
                )
                if global_step % 50 == 0 or global_step == 1 or global_step == max_train_steps:
                    csv_file.flush()
                    print(
                        f"  Step {global_step:4d}/{max_train_steps} | Epoch {epoch:2d} | "
                        f"Loss: {step_loss:.4f} | EMA: {ema_loss:.4f} | LR: {current_lr:.2e} | "
                        f"Peak VRAM: {peak_vram:.0f} MB | Elapsed: {elapsed:.1f}s",
                        flush=True,
                    )

                if val_every > 0 and (global_step % val_every == 0 or global_step == max_train_steps):
                    if global_step not in val_steps_recorded:
                        val_steps_recorded.append(global_step)
                        print(f"[INFO] Snapshot validasi Step {global_step}...", flush=True)
                        run_validation_snapshots(
                            base_model_id=base_model_id,
                            unet=unet,
                            vae=vae,
                            text_encoder=text_encoder,
                            tokenizer=tokenizer,
                            prompts=val_prompts,
                            negative_prompt=cfg["validation"]["negative_prompt"],
                            num_inference_steps=int(cfg["validation"]["num_inference_steps"]),
                            guidance_scale=float(cfg["validation"]["guidance_scale"]),
                            seed=int(cfg["validation"]["seed"]),
                            output_dir=val_dir,
                            step=global_step,
                            device=device,
                            weight_dtype=weight_dtype,
                        )

                if global_step >= max_train_steps:
                    break

    csv_file.close()
    total_time = time.perf_counter() - start_time

    # Ekspor state dict lewat PEFT agar bebas sufiks '.default.'
    unet_lora_state_dict = {k: v.detach().cpu() for k, v in get_peft_model_state_dict(unet).items()}
    StableDiffusionPipeline.save_lora_weights(
        save_directory=str(lora_out_dir),
        unet_lora_layers=unet_lora_state_dict,
        safe_serialization=True,
    )
    weight_file = lora_out_dir / "pytorch_lora_weights.safetensors"
    weight_mb = weight_file.stat().st_size / (1024 ** 2) if weight_file.exists() else 0.0

    loss_plot = plot_training_loss(
        csv_log_path,
        plots_dir / f"training_loss_{run_tag}.png",
        title_suffix=f"(r={cfg['lora']['rank']}, alpha={cfg['lora']['alpha']})",
    )
    prog_labels = [
        "Hero Archer\n(Pangeran)",
        "Cepot Rogue\n(Punakawan)",
        "Demon Boss\n(Rahwana)",
        "Princess Mage\n(Putri Sunda)",
    ][: len(val_prompts)]
    prog_grid = build_progression_grid(
        validation_dir=val_dir,
        steps=val_steps_recorded,
        prompt_labels=prog_labels,
        output_path=val_dir / f"training_progression_{run_tag}.png",
    )

    # Hitung ringkasan loss (EMA & rata-rata per 5 epoch awal vs akhir)
    with csv_log_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    init_loss = float(rows[0]["ema_loss"])
    final_loss = float(rows[-1]["ema_loss"])
    loss_reduction_pct = (1.0 - (final_loss / max(init_loss, 1e-8))) * 100.0

    by_epoch: dict[int, list[float]] = defaultdict(list)
    for r in rows:
        by_epoch[int(r["epoch"])].append(float(r["loss"]))
    ep_keys = sorted(by_epoch.keys())
    early_vals = [v for ep in ep_keys[:5] for v in by_epoch[ep]]
    late_vals = [v for ep in ep_keys[-5:] for v in by_epoch[ep]]
    init_epoch_avg = float(np.mean(early_vals))
    final_epoch_avg = float(np.mean(late_vals))
    epoch_red_pct = (1.0 - (final_epoch_avg / max(init_epoch_avg, 1e-8))) * 100.0

    peak_vram_final = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0

    def _rel(p: Path) -> str:
        try:
            return p.resolve().relative_to(project_root.resolve()).as_posix()
        except ValueError:
            return p.as_posix()

    summary = {
        "run_tag": run_tag,
        "base_model_id": base_model_id,
        "dataset_size": len(metadata_rows),
        "lora_rank": int(cfg["lora"]["rank"]),
        "lora_alpha": int(cfg["lora"]["alpha"]),
        "total_unet_params": total_params,
        "trainable_lora_params": trainable_count,
        "trainable_pct": round(trainable_pct, 4),
        "max_train_steps": max_train_steps,
        "epochs_completed": epoch,
        "initial_ema_loss": round(init_loss, 6),
        "final_ema_loss": round(final_loss, 6),
        "loss_reduction_pct": round(loss_reduction_pct, 2),
        "initial_epoch_avg_loss": round(init_epoch_avg, 6),
        "final_epoch_avg_loss": round(final_epoch_avg, 6),
        "epoch_loss_reduction_pct": round(epoch_red_pct, 2),
        "peak_vram_mb": round(peak_vram_final, 1),
        "training_time_sec": round(total_time, 1),
        "lora_weight_path": _rel(weight_file),
        "lora_weight_size_mb": round(weight_mb, 2),
        "training_log_csv": _rel(csv_log_path),
        "loss_plot_path": _rel(loss_plot),
        "progression_grid_path": _rel(prog_grid),
    }

    summary_path = logs_dir / f"training_summary_{run_tag}.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    del unet, vae, text_encoder, optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(
        f"[DONE] Bobot tersimpan ({weight_mb:.2f} MB) -> {weight_file}\n"
        f"[DONE] Epoch avg loss: {init_epoch_avg:.5f} -> {final_epoch_avg:.5f} ({epoch_red_pct:.1f}% drop) | "
        f"Peak VRAM: {peak_vram_final:.0f} MB | Waktu: {total_time:.1f}s",
        flush=True,
    )
    return summary
