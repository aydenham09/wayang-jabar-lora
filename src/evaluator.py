"""Evaluasi kuantitatif CLIP (Style Similarity & Text-Image Alignment) + LoRA Scale Sweep."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

DEFAULT_BASE_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
DEFAULT_NEGATIVE_PROMPT = (
    "blurry, low quality, worst quality, deformed, mutated, extra limbs, extra fingers, "
    "multiple characters, two people, duplicate, split screen, collage, watermark, signature, text, "
    "cropped head, modern photograph, realistic human skin"
)

BENCHMARK_PROMPTS = [
    {
        "id": "01_arjuna_archer",
        "short_name": "Pangeran Archer\n(RPG Hero)",
        "prompt": (
            "wynggolek_sunda, single character, solo, centered full body game character asset of a heroic Sundanese prince warrior, "
            "traditional West Java Wayang Golek carved painted wooden puppet style, gilded makuta crown, "
            "ornate batik battle attire, stylized RPG character design, clean studio background"
        ),
        "eval_text": "a single traditional Sundanese Wayang Golek carved wooden puppet warrior hero wearing a golden crown and batik attire, RPG game character asset",
        "seed": 2021,
    },
    {
        "id": "02_cepot_rogue",
        "short_name": "Cepot Rogue\n(Punakawan)",
        "prompt": (
            "wynggolek_sunda, single character, solo, centered full body game character asset of a mischievous red-faced Cepot comic rogue, "
            "traditional West Java Sundanese Wayang Golek carved painted wooden puppet style, black headband, "
            "expressive folk smile, colorful batik vest, RPG character design, clean studio background"
        ),
        "eval_text": "a single mischievous red-faced Sundanese Wayang Golek carved wooden puppet rogue wearing a black headband and batik vest, stylized game character",
        "seed": 2032,
    },
    {
        "id": "03_rahwana_boss",
        "short_name": "Rahwana Boss\n(Demon King)",
        "prompt": (
            "wynggolek_sunda, single character, solo, centered full body game character asset of a fierce red-faced demon king boss with fangs, "
            "towering ornate gilded Sundanese crown, traditional West Java Wayang Golek carved wooden puppet style, "
            "royal red velvet and gold-beaded batik armor, RPG boss concept art, clean studio background"
        ),
        "eval_text": "a fierce red-faced demon king Wayang Golek wooden puppet boss wearing a towering golden crown and royal batik armor, RPG character",
        "seed": 2023,
    },
    {
        "id": "04_sinta_mage",
        "short_name": "Putri Sinta\n(Mystic Mage)",
        "prompt": (
            "wynggolek_sunda, single character, solo, centered full body game character asset of a noble Sundanese princess mage, "
            "serene white painted carved wooden face, intricate gold siger headdress, traditional West Java Wayang Golek puppet style, "
            "dark embroidered velvet kebaya and batik skirt, RPG character design, clean studio background"
        ),
        "eval_text": "a single noble Sundanese Wayang Golek wooden puppet princess wearing a golden siger headdress, embroidered kebaya, and batik skirt",
        "seed": 2024,
    },
    {
        "id": "05_hanoman_guardian",
        "short_name": "Hanoman\n(Beast Guardian)",
        "prompt": (
            "wynggolek_sunda, single character, solo, centered full body game character asset of a heroic white ape guardian warrior, "
            "traditional West Java Sundanese Wayang Golek carved painted wooden puppet style, ornate gilded headband, "
            "traditional batik warrior sarong, RPG guardian character concept art, clean studio background"
        ),
        "eval_text": "a single white ape guardian Wayang Golek carved wooden puppet warrior wearing gold ornaments and batik cloth, RPG character",
        "seed": 2025,
    },
    {
        "id": "06_cyber_knight",
        "short_name": "Cyber Sunda\n(OOD Hero)",
        "prompt": (
            "wynggolek_sunda, single character, solo, centered full body game character asset of a futuristic armored sci-fi knight with glowing cyan energy trim, "
            "traditional West Java Sundanese Wayang Golek carved wooden puppet style, gilded makuta crown, "
            "stylized dark batik armor cape, RPG fantasy character concept art, clean studio background"
        ),
        "eval_text": "a stylized futuristic armored knight in traditional Sundanese Wayang Golek carved wooden puppet style with a golden crown and batik armor",
        "seed": 2026,
    },
]


class ClipEvaluator:
    """Hitung CLIP Text-Image Score dan CLIP Visual Style Similarity terhadap dataset Wayang Golek."""

    def __init__(self, model_id: str = "openai/clip-vit-base-patch32", device: torch.device | None = None) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(model_id).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_id)
        self.model.eval()

    @torch.inference_mode()
    def encode_image(self, image: Image.Image) -> torch.Tensor:
        inputs = self.processor(images=image.convert("RGB"), return_tensors="pt").to(self.device)
        feat = self.model.get_image_features(**inputs)
        if not isinstance(feat, torch.Tensor):
            feat = feat.pooler_output
        return feat / feat.norm(dim=-1, keepdim=True)

    @torch.inference_mode()
    def encode_text(self, text: str) -> torch.Tensor:
        inputs = self.processor(text=[text], return_tensors="pt", truncation=True, padding=True).to(self.device)
        feat = self.model.get_text_features(**inputs)
        if not isinstance(feat, torch.Tensor):
            feat = feat.pooler_output
        return feat / feat.norm(dim=-1, keepdim=True)

    @torch.inference_mode()
    def build_reference_centroid(self, image_paths: list[Path]) -> torch.Tensor:
        feats = [self.encode_image(Image.open(p).convert("RGB")) for p in image_paths]
        centroid = torch.cat(feats, dim=0).mean(dim=0, keepdim=True)
        return centroid / centroid.norm(dim=-1, keepdim=True)

    @torch.inference_mode()
    def score_image(self, image: Image.Image, eval_text: str, reference_centroid: torch.Tensor) -> dict[str, float]:
        img_feat = self.encode_image(image)
        txt_feat = self.encode_text(eval_text)
        return {
            "clip_text_score": round(float((img_feat @ txt_feat.T).item() * 100.0), 2),
            "wayang_style_similarity": round(float((img_feat @ reference_centroid.T).item() * 100.0), 2),
        }


def save_before_after_grid(records: list[dict[str, Any]], output_path: Path, base_dir: Path | None = None) -> Path:
    n = len(records)
    fig, axes = plt.subplots(n, 2, figsize=(8.8, n * 3.8), dpi=150)
    axes_arr = np.atleast_2d(axes)

    for idx, rec in enumerate(records):
        b_p = Path(rec["base_image_path"])
        l_p = Path(rec["lora_image_path"])
        if base_dir is not None and not b_p.is_absolute():
            b_p = base_dir / b_p
        if base_dir is not None and not l_p.is_absolute():
            l_p = base_dir / l_p

        ax_l, ax_r = axes_arr[idx, 0], axes_arr[idx, 1]
        ax_l.imshow(Image.open(b_p).convert("RGB"))
        ax_l.set_xticks([])
        ax_l.set_yticks([])
        ax_l.set_title(
            f"BEFORE (Base SD v1.5)\nStyle: {rec['base_metrics']['wayang_style_similarity']:.1f} | Text: {rec['base_metrics']['clip_text_score']:.1f}",
            fontsize=9.5,
            color="#374151",
        )
        ax_l.set_ylabel(rec["short_name"], fontsize=10, fontweight="bold")

        ax_r.imshow(Image.open(l_p).convert("RGB"))
        ax_r.set_xticks([])
        ax_r.set_yticks([])
        delta = rec["lora_metrics"]["wayang_style_similarity"] - rec["base_metrics"]["wayang_style_similarity"]
        ax_r.set_title(
            f"AFTER (Wayang Golek LoRA)\nStyle: {rec['lora_metrics']['wayang_style_similarity']:.1f} ({delta:+.1f}) | Text: {rec['lora_metrics']['clip_text_score']:.1f}",
            fontsize=9.5,
            color="#991B1B",
            fontweight="bold",
        )

    fig.suptitle("Evaluasi Before vs After Fine-Tuning LoRA — Karakter Aset Game Wayang Jawa Barat", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_lora_scale_sweep_grid(images_by_scale: list[tuple[float, Image.Image]], prompt_title: str, output_path: Path) -> Path:
    n = len(images_by_scale)
    fig, axes = plt.subplots(1, n, figsize=(n * 3.0, 3.4), dpi=150)
    if n == 1:
        axes = [axes]
    for ax, (scale, img) in zip(axes, images_by_scale):
        ax.imshow(img)
        ax.axis("off")
        ax.set_title("Scale 0.0\n(Base SD 1.5)" if scale == 0.0 else f"LoRA Scale {scale:.2f}", fontsize=10, fontweight="bold")
    fig.suptitle(f"Kontrol Intensitas Gaya Wayang Golek via LoRA Scale — {prompt_title}", fontsize=11.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_evaluation_metrics(eval_summary: dict[str, Any], output_path: Path) -> Path:
    items = eval_summary["per_prompt"]
    names = [x["short_name"] for x in items]
    base_style = [x["base_metrics"]["wayang_style_similarity"] for x in items]
    lora_style = [x["lora_metrics"]["wayang_style_similarity"] for x in items]
    base_txt = [x["base_metrics"]["clip_text_score"] for x in items]
    lora_txt = [x["lora_metrics"]["clip_text_score"] for x in items]

    x = np.arange(len(names))
    w = 0.36
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=160)

    b1 = ax1.bar(x - w / 2, base_style, w, label="Base SD v1.5 (Before)", color="#9CA3AF")
    b2 = ax1.bar(x + w / 2, lora_style, w, label="Wayang Golek LoRA (After)", color="#B91C1C")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=20, ha="right", fontsize=8.5)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("CLIP Cosine Similarity x 100")
    ax1.set_title("Kemiripan Visual Gaya Wayang Golek (vs Dataset Referensi)", fontweight="bold")
    ax1.legend(loc="upper center", ncol=2, fontsize=8.5)
    ax1.grid(axis="y", alpha=0.25)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)

    t1 = ax2.bar(x - w / 2, base_txt, w, label="Base SD v1.5 (Before)", color="#9CA3AF")
    t2 = ax2.bar(x + w / 2, lora_txt, w, label="Wayang Golek LoRA (After)", color="#1D4ED8")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=20, ha="right", fontsize=8.5)
    ax2.set_ylim(0, max(base_txt + lora_txt) * 1.28)
    ax2.set_ylabel("CLIP Text-Image Score x 100")
    ax2.set_title("Kesesuaian Prompt Karakter Aset Game (CLIP Score)", fontweight="bold")
    ax2.legend(loc="upper center", ncol=2, fontsize=8.5)
    ax2.grid(axis="y", alpha=0.25)
    for bar in list(t1) + list(t2):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)

    fig.suptitle(
        f"Evaluasi CLIP — Rata-rata Style Similarity: {eval_summary['avg_base_style_similarity']:.2f} -> "
        f"{eval_summary['avg_lora_style_similarity']:.2f} ({eval_summary['avg_style_gain']:+.2f})",
        fontsize=11.5,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _generate_one(
    pipe: StableDiffusionPipeline,
    device: torch.device,
    prompt: str,
    use_lora: bool,
    lora_scale: float,
    seed: int,
    steps: int,
    guidance_scale: float,
) -> tuple[Image.Image, float, float]:
    if use_lora and lora_scale > 0.0:
        pipe.enable_lora()
        cross_kwargs = {"scale": float(lora_scale)}
    else:
        pipe.disable_lora()
        cross_kwargs = None

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    gen = torch.Generator(device=device).manual_seed(int(seed))
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = pipe(
            prompt=prompt,
            negative_prompt=DEFAULT_NEGATIVE_PROMPT,
            num_inference_steps=int(steps),
            guidance_scale=float(guidance_scale),
            width=512,
            height=512,
            generator=gen,
            cross_attention_kwargs=cross_kwargs,
        )
    if device.type == "cuda":
        torch.cuda.synchronize()
        peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 2)
    else:
        peak_vram = 0.0
    return out.images[0], round(time.perf_counter() - t0, 2), round(peak_vram, 1)


def run_before_after_evaluation(
    project_root: Path,
    lora_rel_path: str = "outputs/lora_weights/wayang_golek_r16",
    lora_scale: float = 0.85,
    steps: int = 30,
    guidance_scale: float = 7.5,
    base_model_id: str = DEFAULT_BASE_MODEL,
) -> dict[str, Any]:
    """Generate 6 pasangan Before vs After + Scale Sweep lalu hitung metrik CLIP."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    lora_path = project_root / lora_rel_path
    comp_dir = project_root / "outputs/comparisons"
    plots_dir = project_root / "outputs/plots"
    logs_dir = project_root / "outputs/logs"
    for d in (comp_dir, plots_dir, logs_dir):
        d.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Memuat SD v1.5 + LoRA dari {lora_path}...", flush=True)
    pipe = StableDiffusionPipeline.from_pretrained(
        base_model_id,
        dtype=dtype,
        safety_checker=None,
        requires_safety_checker=False,
    )
    sched = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    sched.config.use_karras_sigmas = True
    pipe.scheduler = sched
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    if hasattr(pipe, "enable_attention_slicing"):
        pipe.enable_attention_slicing()
    if hasattr(pipe.vae, "enable_slicing"):
        pipe.vae.enable_slicing()
    pipe.load_lora_weights(str(lora_path))

    records: list[dict[str, Any]] = []
    for item in BENCHMARK_PROMPTS:
        print(f"  Generate pasangan Before vs After: {item['id']}...", flush=True)
        base_img, base_lat, base_vram = _generate_one(
            pipe, device, item["prompt"], use_lora=False, lora_scale=0.0, seed=item["seed"], steps=steps, guidance_scale=guidance_scale
        )
        lora_img, lora_lat, lora_vram = _generate_one(
            pipe, device, item["prompt"], use_lora=True, lora_scale=lora_scale, seed=item["seed"], steps=steps, guidance_scale=guidance_scale
        )
        base_p = comp_dir / f"{item['id']}_before_base.png"
        lora_p = comp_dir / f"{item['id']}_after_lora.png"
        base_img.save(base_p)
        lora_img.save(lora_p)
        records.append(
            {
                "id": item["id"],
                "short_name": item["short_name"],
                "prompt": item["prompt"],
                "eval_text": item["eval_text"],
                "seed": item["seed"],
                "base_image_path": base_p.relative_to(project_root).as_posix(),
                "lora_image_path": lora_p.relative_to(project_root).as_posix(),
                "base_latency_sec": base_lat,
                "lora_latency_sec": lora_lat,
                "base_vram_mb": base_vram,
                "lora_vram_mb": lora_vram,
            }
        )

    print("[INFO] Generate LoRA scale sweep (0.0 -> 0.4 -> 0.7 -> 0.9 -> 1.1)...", flush=True)
    sweep_item = BENCHMARK_PROMPTS[0]
    sweep_imgs: list[tuple[float, Image.Image]] = []
    for sc in (0.0, 0.4, 0.7, 0.9, 1.1):
        img, _, _ = _generate_one(
            pipe, device, sweep_item["prompt"], use_lora=(sc > 0.0), lora_scale=sc, seed=sweep_item["seed"], steps=steps, guidance_scale=guidance_scale
        )
        sweep_imgs.append((sc, img))
    save_lora_scale_sweep_grid(sweep_imgs, "Pangeran Archer (RPG Hero)", comp_dir / "lora_scale_sweep.png")

    del pipe
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("[INFO] Menghitung skor CLIP (Style Similarity & Text-Image Alignment)...", flush=True)
    evaluator = ClipEvaluator(device=device)
    ref_images = sorted((project_root / "data/processed").glob("*.png"))
    ref_centroid = evaluator.build_reference_centroid(ref_images)

    for rec in records:
        rec["base_metrics"] = evaluator.score_image(Image.open(project_root / rec["base_image_path"]), rec["eval_text"], ref_centroid)
        rec["lora_metrics"] = evaluator.score_image(Image.open(project_root / rec["lora_image_path"]), rec["eval_text"], ref_centroid)

    avg_base_style = sum(r["base_metrics"]["wayang_style_similarity"] for r in records) / len(records)
    avg_lora_style = sum(r["lora_metrics"]["wayang_style_similarity"] for r in records) / len(records)
    avg_base_text = sum(r["base_metrics"]["clip_text_score"] for r in records) / len(records)
    avg_lora_text = sum(r["lora_metrics"]["clip_text_score"] for r in records) / len(records)
    avg_base_lat = sum(r["base_latency_sec"] for r in records) / len(records)
    avg_lora_lat = sum(r["lora_latency_sec"] for r in records) / len(records)

    summary = {
        "lora_path": lora_path.relative_to(project_root).as_posix(),
        "lora_scale": lora_scale,
        "steps": steps,
        "guidance_scale": guidance_scale,
        "reference_dataset_count": len(ref_images),
        "avg_base_style_similarity": round(avg_base_style, 2),
        "avg_lora_style_similarity": round(avg_lora_style, 2),
        "avg_style_gain": round(avg_lora_style - avg_base_style, 2),
        "avg_base_clip_text_score": round(avg_base_text, 2),
        "avg_lora_clip_text_score": round(avg_lora_text, 2),
        "avg_text_gain": round(avg_lora_text - avg_base_text, 2),
        "avg_base_latency_sec": round(avg_base_lat, 2),
        "avg_lora_latency_sec": round(avg_lora_lat, 2),
        "per_prompt": records,
    }

    (logs_dir / "evaluation_results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    save_before_after_grid(records, comp_dir / "before_vs_after_grid.png", base_dir=project_root)
    plot_evaluation_metrics(summary, plots_dir / "evaluation_metrics.png")

    del evaluator
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(
        f"[DONE] Style Similarity: {avg_base_style:.2f} -> {avg_lora_style:.2f} ({avg_lora_style - avg_base_style:+.2f})\n"
        f"[DONE] CLIP Text Score:  {avg_base_text:.2f} -> {avg_lora_text:.2f} ({avg_lora_text - avg_base_text:+.2f})",
        flush=True,
    )
    return summary
