"""Inference lokal Stable Diffusion v1.5 + LoRA hemat VRAM untuk RTX 3060 6 GB.

Satu pipeline SD v1.5 dimuat sekali lalu dapat berpindah antara mode Before (Base)
dan After (LoRA) tanpa memuat ulang model dasar.
"""

from __future__ import annotations

import gc
import inspect
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline
from PIL import Image

DEFAULT_BASE_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
DEFAULT_LORA_PATH = Path("outputs/lora_weights/wayang_golek_r16/pytorch_lora_weights.safetensors")
TRIGGER_TOKEN = "wynggolek_sunda"

DEFAULT_NEGATIVE_PROMPT = (
    "blurry, low quality, worst quality, deformed, mutated, extra limbs, extra fingers, "
    "multiple characters, two people, duplicate, split screen, collage, watermark, signature, text, "
    "cropped head, modern photograph, realistic human skin"
)

STYLE_PRESETS: dict[str, dict[str, Any]] = {
    "2d_stylized_rpg": {
        "key": "2d_stylized_rpg",
        "label": "2D Stylized RPG (scale=0.60)",
        "short_label": "2D Stylized RPG",
        "lora_scale": 0.60,
        "guidance_scale": 7.5,
        "num_inference_steps": 30,
        "prompt_prefix": (
            "wynggolek_sunda, 2D stylized RPG game character sprite illustration, "
            "crisp cel-shaded digital painting, clean bold lineart, single character, solo, "
            "centered full body standing pose"
        ),
        "prompt_suffix": (
            "Sundanese Wayang Golek cultural motifs, gilded headdress and batik armor attire, "
            "plain solid light studio background, full figure head to toe"
        ),
        "negative_prompt": (
            "blurry, low quality, worst quality, deformed, mutated, extra limbs, extra fingers, "
            "multiple characters, two people, duplicate, split screen, collage, watermark, signature, text, "
            "cropped head, cropped feet, floating head, disembodied head, mask only, bust portrait, headshot, "
            "realistic photograph, wooden display stand, cluttered background, decorative border, picture frame, "
            "circular frame, circle background, medallion, round emblem"
        ),
        "description": (
            "Gaya ilustrasi 2D RPG modern dengan garis tegas dan ornamen Wayang Golek Sunda "
            "(LoRA scale 0.60)."
        ),
    },
    "puppet_wayang": {
        "key": "puppet_wayang",
        "label": "Puppet Wayang (scale=0.85)",
        "short_label": "Puppet Wayang",
        "lora_scale": 0.85,
        "guidance_scale": 7.5,
        "num_inference_steps": 30,
        "prompt_prefix": (
            "wynggolek_sunda, single character, solo, centered full body game character asset"
        ),
        "prompt_suffix": (
            "traditional West Java Sundanese Wayang Golek carved painted wooden puppet style, "
            "ornate gilded crown, batik attire, clean studio background"
        ),
        "negative_prompt": DEFAULT_NEGATIVE_PROMPT,
        "description": (
            "Gaya boneka kayu ukir Wayang Golek Jawa Barat autentik sesuai hasil evaluasi Peran 2 "
            "(LoRA scale 0.85)."
        ),
    },
}

STYLE_PRESET_ALIASES: dict[str, str] = {
    "2d_stylized_rpg": "2d_stylized_rpg",
    "2d stylized rpg (scale=0.60)": "2d_stylized_rpg",
    "2d stylized rpg": "2d_stylized_rpg",
    "2d": "2d_stylized_rpg",
    "puppet_wayang": "puppet_wayang",
    "puppet wayang (scale=0.85)": "puppet_wayang",
    "puppet wayang": "puppet_wayang",
    "puppet": "puppet_wayang",
}

CHARACTER_ROSTER: list[dict[str, Any]] = [
    {
        "id": "01_arjuna_archer",
        "name": "Pangeran Arjuna",
        "short_name": "Pangeran Archer\n(RPG Hero)",
        "role": "RPG Hero / Archer",
        "faction": "hero",
        "hp": 115,
        "mp": 80,
        "atk": 88,
        "defense": 68,
        "skill": "Panah Pasopati",
        "seed": 2021,
        "prompt": (
            "wynggolek_sunda, single character, solo, centered full body game character asset of a heroic Sundanese prince warrior, "
            "traditional West Java Wayang Golek carved painted wooden puppet style, gilded makuta crown, "
            "ornate batik battle attire, stylized RPG character design, clean studio background"
        ),
        "prompt_2d": (
            "wynggolek_sunda, 2D stylized RPG game character sprite illustration, crisp cel-shaded digital painting, "
            "clean bold lineart, single character, solo, full body standing pose from head to boots of a heroic "
            "Sundanese prince archer holding a golden bow, gilded makuta crown, ornate sogan batik battle attire, "
            "West Java Wayang Golek cultural motifs, plain flat solid off-white background"
        ),
        "eval_text": (
            "a single traditional Sundanese Wayang Golek carved wooden puppet warrior hero "
            "wearing a golden crown and batik attire, RPG game character asset"
        ),
    },
    {
        "id": "02_cepot_rogue",
        "name": "Cepot",
        "short_name": "Cepot Rogue\n(Punakawan)",
        "role": "Punakawan / Rogue",
        "faction": "hero",
        "hp": 95,
        "mp": 70,
        "atk": 92,
        "defense": 58,
        "skill": "Tipu Daya Punakawan",
        "seed": 2032,
        "prompt": (
            "wynggolek_sunda, single character, solo, centered full body game character asset of a mischievous red-faced Cepot comic rogue, "
            "traditional West Java Sundanese Wayang Golek carved painted wooden puppet style, black headband, "
            "expressive folk smile, colorful batik vest, RPG character design, clean studio background"
        ),
        "prompt_2d": (
            "wynggolek_sunda, 2D stylized RPG game character sprite illustration, crisp cel-shaded digital painting, "
            "clean bold lineart, single character, solo, centered full body standing pose of a mischievous red-faced "
            "Sundanese Cepot comic rogue, black iket headband, expressive folk grin, colorful batik vest and sarong, "
            "West Java Wayang Golek cultural motifs, plain solid light studio background"
        ),
        "eval_text": (
            "a single mischievous red-faced Sundanese Wayang Golek carved wooden puppet rogue "
            "wearing a black headband and batik vest, stylized game character"
        ),
    },
    {
        "id": "03_rahwana_boss",
        "name": "Rahwana",
        "short_name": "Rahwana Boss\n(Demon King)",
        "role": "Demon King / Boss",
        "faction": "boss",
        "hp": 320,
        "mp": 140,
        "atk": 98,
        "defense": 86,
        "skill": "Murka Dasamuka",
        "seed": 2023,
        "prompt": (
            "wynggolek_sunda, single character, solo, centered full body game character asset of a fierce red-faced demon king boss with fangs, "
            "towering ornate gilded Sundanese crown, traditional West Java Wayang Golek carved wooden puppet style, "
            "royal red velvet and gold-beaded batik armor, RPG boss concept art, clean studio background"
        ),
        "prompt_2d": (
            "wynggolek_sunda, 2D stylized RPG game character sprite illustration, crisp cel-shaded digital painting, "
            "clean bold lineart, single character, solo, full body standing warrior from head to boots showing armored torso "
            "arms legs and boots of a fierce red-faced demon king boss with fangs, towering ornate gilded Sundanese crown, "
            "royal red and gold batik armor cape and weapon, West Java Wayang Golek cultural motifs, plain flat solid light background"
        ),
        "eval_text": (
            "a fierce red-faced demon king Wayang Golek wooden puppet boss wearing a towering golden crown "
            "and royal batik armor, RPG character"
        ),
    },
    {
        "id": "04_sinta_mage",
        "name": "Putri Sinta",
        "short_name": "Putri Sinta\n(Mystic Mage)",
        "role": "Mystic Mage",
        "faction": "hero",
        "hp": 100,
        "mp": 135,
        "atk": 84,
        "defense": 64,
        "skill": "Cahaya Priangan",
        "seed": 2024,
        "prompt": (
            "wynggolek_sunda, single character, solo, centered full body game character asset of a noble Sundanese princess mage, "
            "serene white painted carved wooden face, intricate gold siger headdress, traditional West Java Wayang Golek puppet style, "
            "dark embroidered velvet kebaya and batik skirt, RPG character design, clean studio background"
        ),
        "prompt_2d": (
            "wynggolek_sunda, 2D stylized RPG game character sprite illustration, crisp cel-shaded digital painting, "
            "clean bold lineart, single character, solo, centered full body standing pose of a noble Sundanese princess mage, "
            "serene white stylized face, intricate gold siger headdress, dark embroidered kebaya and batik skirt, "
            "West Java Wayang Golek cultural motifs, plain solid light studio background"
        ),
        "eval_text": (
            "a single noble Sundanese Wayang Golek wooden puppet princess wearing a golden siger headdress, "
            "embroidered kebaya, and batik skirt"
        ),
    },
    {
        "id": "05_hanoman_guardian",
        "name": "Hanoman",
        "short_name": "Hanoman\n(Beast Guardian)",
        "role": "Beast Guardian",
        "faction": "hero",
        "hp": 150,
        "mp": 65,
        "atk": 86,
        "defense": 94,
        "skill": "Benteng Bayu",
        "seed": 2025,
        "prompt": (
            "wynggolek_sunda, single character, solo, centered full body game character asset of a heroic white ape guardian warrior, "
            "traditional West Java Sundanese Wayang Golek carved painted wooden puppet style, ornate gilded headband, "
            "traditional batik warrior sarong, RPG guardian character concept art, clean studio background"
        ),
        "prompt_2d": (
            "wynggolek_sunda, 2D stylized RPG game character sprite illustration, crisp cel-shaded digital painting, "
            "clean bold lineart, single character, solo, centered full body standing pose of a heroic white ape guardian warrior, "
            "ornate gilded headband and gold bracers, traditional Sundanese batik warrior sarong, "
            "West Java Wayang Golek cultural motifs, plain solid light studio background"
        ),
        "eval_text": (
            "a single white ape guardian Wayang Golek carved wooden puppet warrior wearing gold ornaments "
            "and batik cloth, RPG character"
        ),
    },
    {
        "id": "06_cyber_knight",
        "name": "Cyber Sunda",
        "short_name": "Cyber Sunda\n(OOD Hero)",
        "role": "OOD Cyber Knight",
        "faction": "hero",
        "hp": 135,
        "mp": 95,
        "atk": 90,
        "defense": 85,
        "skill": "Sabetan Siber",
        "seed": 2026,
        "prompt": (
            "wynggolek_sunda, single character, solo, centered full body game character asset of a futuristic armored sci-fi knight with glowing cyan energy trim, "
            "traditional West Java Sundanese Wayang Golek carved wooden puppet style, gilded makuta crown, "
            "stylized dark batik armor cape, RPG fantasy character concept art, clean studio background"
        ),
        "prompt_2d": (
            "wynggolek_sunda, 2D stylized RPG game character sprite illustration, crisp cel-shaded digital painting, "
            "clean bold lineart, single character, solo, full body standing pose from head to boots showing armored legs "
            "and feet of a futuristic armored sci-fi knight with glowing cyan energy trim, gilded Sundanese makuta crown, "
            "stylized dark batik armor cape, West Java Wayang Golek cultural motifs, plain flat solid light background"
        ),
        "eval_text": (
            "a stylized futuristic armored knight in traditional Sundanese Wayang Golek carved wooden puppet style "
            "with a golden crown and batik armor"
        ),
    },
]


@dataclass
class GenerationResult:
    """Hasil satu kali inferensi beserta telemetri waktu dan VRAM."""

    image: Image.Image
    prompt: str
    negative_prompt: str
    seed: int
    steps: int
    guidance_scale: float
    use_lora: bool
    lora_scale: float
    preset_key: str
    preset_label: str
    latency_sec: float
    peak_vram_mb: float
    allocated_vram_mb: float
    width: int
    height: int
    pipeline_load_count: int

    def to_metadata(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("image", None)
        return data


def resolve_preset(preset: str = "puppet_wayang") -> dict[str, Any]:
    """Kembalikan konfigurasi preset berdasarkan key atau label tampilan."""
    normalized = preset.strip().lower()
    key = STYLE_PRESET_ALIASES.get(normalized)
    if key is None:
        valid = ", ".join(f"{k} ('{v['label']}')" for k, v in STYLE_PRESETS.items())
        raise ValueError(f"Preset gaya tidak dikenal: '{preset}'. Pilihan valid: {valid}")
    return dict(STYLE_PRESETS[key])


def list_style_presets() -> list[dict[str, Any]]:
    """Daftar preset gaya yang tersedia untuk UI dan notebook."""
    return [dict(v) for v in STYLE_PRESETS.values()]


def build_styled_prompt(
    subject_prompt: str,
    preset: str = "puppet_wayang",
    include_trigger: bool = True,
) -> tuple[str, str]:
    """Gabungkan deskripsi karakter dengan template preset tanpa menggandakan trigger token."""
    cfg = resolve_preset(preset)
    cleaned = subject_prompt.strip().strip(",")
    lowered = cleaned.lower()

    if TRIGGER_TOKEN in lowered:
        prompt = cleaned
        if cfg["key"] == "2d_stylized_rpg" and "2d stylized" not in lowered:
            prompt = f"{cfg['prompt_prefix']}, {cleaned}, {cfg['prompt_suffix']}"
    else:
        prefix = cfg["prompt_prefix"] if include_trigger else cfg["prompt_prefix"].replace(f"{TRIGGER_TOKEN}, ", "")
        prompt = f"{prefix} of {cleaned}, {cfg['prompt_suffix']}"

    # Hindari duplikasi trigger token jika prefix juga memuatnya.
    parts = [p.strip() for p in prompt.split(",") if p.strip()]
    seen_trigger = False
    deduped: list[str] = []
    for part in parts:
        if part.lower() == TRIGGER_TOKEN:
            if seen_trigger:
                continue
            seen_trigger = True
        deduped.append(part)

    return ", ".join(deduped), str(cfg["negative_prompt"])


def _resolve_lora_load_args(lora_path: Path) -> tuple[str, str | None]:
    """Terima direktori bobot maupun path langsung ke file .safetensors."""
    resolved = Path(lora_path)
    if not resolved.exists():
        raise FileNotFoundError(f"Bobot LoRA tidak ditemukan di: {resolved}")
    if resolved.is_file():
        return str(resolved.parent), resolved.name
    weight_file = resolved / "pytorch_lora_weights.safetensors"
    if not weight_file.exists():
        raise FileNotFoundError(f"File pytorch_lora_weights.safetensors tidak ditemukan di: {resolved}")
    return str(resolved), weight_file.name


def _get_dtype_kwarg() -> str:
    """Sesuaikan nama argumen dtype dengan versi diffusers yang terpasang."""
    params = inspect.signature(StableDiffusionPipeline.from_pretrained).parameters
    return "dtype" if "dtype" in params else "torch_dtype"


class WayangLoRAGenerator:
    """Generator lokal SD v1.5 hemat VRAM (1 pipeline untuk Before & After)."""

    def __init__(
        self,
        base_model_id: str = DEFAULT_BASE_MODEL,
        lora_path: str | Path = DEFAULT_LORA_PATH,
        device: str | torch.device | None = None,
        enable_cpu_offload: bool = False,
        enable_vae_tiling: bool = True,
        auto_load: bool = False,
    ) -> None:
        self.base_model_id = base_model_id
        self.lora_path = Path(lora_path)
        self.device = torch.device(device) if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.enable_cpu_offload = bool(enable_cpu_offload and self.device.type == "cuda")
        self.enable_vae_tiling = bool(enable_vae_tiling)

        self.pipe: StableDiffusionPipeline | None = None
        self.lora_loaded: bool = False
        self.active_mode: str = "unloaded"
        self.active_lora_scale: float = 0.0
        self.pipeline_load_count: int = 0
        self.load_time_sec: float = 0.0

        if auto_load:
            self.load()

    def load(self) -> WayangLoRAGenerator:
        """Muat 1 pipeline SD v1.5 beserta adapter LoRA sekali saja ke memori."""
        if self.pipe is not None:
            return self

        t0 = time.perf_counter()
        dtype_key = _get_dtype_kwarg()
        load_kwargs: dict[str, Any] = {
            dtype_key: self.dtype,
            "safety_checker": None,
            "feature_extractor": None,
            "requires_safety_checker": False,
        }
        if self.dtype == torch.float16:
            try:
                pipe = StableDiffusionPipeline.from_pretrained(
                    self.base_model_id,
                    variant="fp16",
                    use_safetensors=True,
                    **load_kwargs,
                )
            except (OSError, ValueError):
                pipe = StableDiffusionPipeline.from_pretrained(self.base_model_id, **load_kwargs)
        else:
            pipe = StableDiffusionPipeline.from_pretrained(self.base_model_id, **load_kwargs)

        scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
        scheduler.config.use_karras_sigmas = True
        pipe.scheduler = scheduler
        pipe.set_progress_bar_config(disable=True)

        # Optimasi VRAM agar inferensi 512x512 tetap aman di GPU 6 GB (RTX 3060).
        if hasattr(pipe, "enable_attention_slicing"):
            pipe.enable_attention_slicing("auto")
        if hasattr(pipe.vae, "enable_slicing"):
            pipe.vae.enable_slicing()
        if self.enable_vae_tiling and hasattr(pipe.vae, "enable_tiling"):
            pipe.vae.enable_tiling()

        if self.enable_cpu_offload and hasattr(pipe, "enable_model_cpu_offload"):
            pipe.enable_model_cpu_offload()
        else:
            pipe = pipe.to(self.device)

        lora_dir, weight_name = _resolve_lora_load_args(self.lora_path)
        pipe.load_lora_weights(lora_dir, weight_name=weight_name)
        pipe.enable_lora()

        self.pipe = pipe
        self.lora_loaded = True
        self.active_mode = "after"
        self.active_lora_scale = STYLE_PRESETS["puppet_wayang"]["lora_scale"]
        self.pipeline_load_count += 1
        self.load_time_sec = round(time.perf_counter() - t0, 2)
        return self

    def switch_mode(self, use_lora: bool, lora_scale: float | None = None) -> None:
        """Pindah Before (Base SD 1.5) vs After (LoRA) di pipeline tunggal tanpa reload."""
        if self.pipe is None:
            self.load()
        assert self.pipe is not None

        effective_scale = float(lora_scale) if lora_scale is not None else 0.85
        if use_lora and effective_scale > 0.0:
            self.pipe.enable_lora()
            self.active_mode = "after"
            self.active_lora_scale = effective_scale
        else:
            self.pipe.disable_lora()
            self.active_mode = "before"
            self.active_lora_scale = 0.0

    def get_vram_stats(self) -> dict[str, Any]:
        """Ambil ringkasan penggunaan memori GPU saat ini."""
        if self.device.type != "cuda" or not torch.cuda.is_available():
            return {
                "device": str(self.device),
                "gpu_name": "CPU",
                "total_vram_mb": 0.0,
                "allocated_vram_mb": 0.0,
                "reserved_vram_mb": 0.0,
                "peak_vram_mb": 0.0,
                "safe_for_6gb": True,
                "pipeline_load_count": self.pipeline_load_count,
            }

        props = torch.cuda.get_device_properties(self.device)
        total_mb = props.total_memory / (1024 ** 2)
        allocated_mb = torch.cuda.memory_allocated(self.device) / (1024 ** 2)
        reserved_mb = torch.cuda.memory_reserved(self.device) / (1024 ** 2)
        peak_mb = torch.cuda.max_memory_allocated(self.device) / (1024 ** 2)
        return {
            "device": str(self.device),
            "gpu_name": props.name,
            "total_vram_mb": round(total_mb, 1),
            "allocated_vram_mb": round(allocated_mb, 1),
            "reserved_vram_mb": round(reserved_mb, 1),
            "peak_vram_mb": round(peak_mb, 1),
            "safe_for_6gb": peak_mb < 5600.0,
            "pipeline_load_count": self.pipeline_load_count,
        }

    def generate(
        self,
        prompt: str,
        *,
        preset: str = "puppet_wayang",
        use_lora: bool = True,
        lora_scale: float | None = None,
        negative_prompt: str | None = None,
        seed: int = 42,
        steps: int | None = None,
        guidance_scale: float | None = None,
        width: int = 512,
        height: int = 512,
        compose_with_preset: bool = False,
    ) -> GenerationResult:
        """Generate satu gambar 512x512 pada mode Before atau After memakai pipeline tunggal."""
        if self.pipe is None:
            self.load()
        assert self.pipe is not None

        preset_cfg = resolve_preset(preset)
        effective_scale = float(preset_cfg["lora_scale"] if lora_scale is None else lora_scale)
        effective_steps = int(preset_cfg["num_inference_steps"] if steps is None else steps)
        effective_guidance = float(preset_cfg["guidance_scale"] if guidance_scale is None else guidance_scale)

        if compose_with_preset:
            final_prompt, default_neg = build_styled_prompt(prompt, preset=preset_cfg["key"])
        else:
            final_prompt = prompt.strip()
            default_neg = str(preset_cfg["negative_prompt"])
        final_neg = default_neg if negative_prompt is None else negative_prompt

        self.switch_mode(use_lora=use_lora, lora_scale=effective_scale)
        cross_kwargs = {"scale": effective_scale} if (use_lora and effective_scale > 0.0) else None

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)

        gen_device = torch.device("cpu") if self.enable_cpu_offload else self.device
        generator = torch.Generator(device=gen_device).manual_seed(int(seed))

        t0 = time.perf_counter()
        with torch.inference_mode():
            out = self.pipe(
                prompt=final_prompt,
                negative_prompt=final_neg,
                num_inference_steps=effective_steps,
                guidance_scale=effective_guidance,
                width=int(width),
                height=int(height),
                generator=generator,
                cross_attention_kwargs=cross_kwargs,
            )

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            peak_vram = torch.cuda.max_memory_allocated(self.device) / (1024 ** 2)
            alloc_vram = torch.cuda.memory_allocated(self.device) / (1024 ** 2)
        else:
            peak_vram = 0.0
            alloc_vram = 0.0

        return GenerationResult(
            image=out.images[0],
            prompt=final_prompt,
            negative_prompt=final_neg,
            seed=int(seed),
            steps=effective_steps,
            guidance_scale=effective_guidance,
            use_lora=bool(use_lora and effective_scale > 0.0),
            lora_scale=effective_scale if (use_lora and effective_scale > 0.0) else 0.0,
            preset_key=str(preset_cfg["key"]),
            preset_label=str(preset_cfg["label"]),
            latency_sec=round(time.perf_counter() - t0, 2),
            peak_vram_mb=round(peak_vram, 1),
            allocated_vram_mb=round(alloc_vram, 1),
            width=int(width),
            height=int(height),
            pipeline_load_count=self.pipeline_load_count,
        )

    def generate_before_after(
        self,
        prompt: str,
        *,
        preset: str = "puppet_wayang",
        lora_scale: float | None = None,
        negative_prompt: str | None = None,
        seed: int = 42,
        steps: int | None = None,
        guidance_scale: float | None = None,
        width: int = 512,
        height: int = 512,
        compose_with_preset: bool = False,
    ) -> dict[str, GenerationResult]:
        """Generate pasangan Before (Base) dan After (LoRA) dengan seed identik pada 1 pipeline."""
        before = self.generate(
            prompt,
            preset=preset,
            use_lora=False,
            lora_scale=0.0,
            negative_prompt=negative_prompt,
            seed=seed,
            steps=steps,
            guidance_scale=guidance_scale,
            width=width,
            height=height,
            compose_with_preset=compose_with_preset,
        )
        after = self.generate(
            prompt,
            preset=preset,
            use_lora=True,
            lora_scale=lora_scale,
            negative_prompt=negative_prompt,
            seed=seed,
            steps=steps,
            guidance_scale=guidance_scale,
            width=width,
            height=height,
            compose_with_preset=compose_with_preset,
        )
        return {"before": before, "after": after}

    def generate_2d_roster(
        self,
        output_raw_dir: Path,
        roster: list[dict[str, Any]] | None = None,
        *,
        steps: int = 30,
        guidance_scale: float = 7.5,
        lora_scale: float | None = None,
        overwrite: bool = False,
        project_root: Path | None = None,
    ) -> list[dict[str, Any]]:
        """Generate 6 karakter roster dalam preset 2D Stylized RPG (scale=0.60)."""
        items = CHARACTER_ROSTER if roster is None else roster
        preset_cfg = resolve_preset("2d_stylized_rpg")
        scale = float(preset_cfg["lora_scale"] if lora_scale is None else lora_scale)
        output_raw_dir.mkdir(parents=True, exist_ok=True)

        def _fmt_path(p: Path) -> str:
            if project_root is not None:
                try:
                    return p.resolve().relative_to(project_root.resolve()).as_posix()
                except ValueError:
                    pass
            return p.as_posix()

        records: list[dict[str, Any]] = []
        for char in items:
            raw_path = output_raw_dir / f"{char['id']}_after_2d_raw.png"
            prompt_2d = char.get("prompt_2d") or build_styled_prompt(char["prompt"], preset="2d_stylized_rpg")[0]
            if raw_path.exists() and not overwrite:
                records.append(
                    {
                        "id": char["id"],
                        "name": char["name"],
                        "short_name": char["short_name"],
                        "role": char["role"],
                        "seed": int(char["seed"]),
                        "prompt": prompt_2d,
                        "eval_text": char["eval_text"],
                        "preset_key": preset_cfg["key"],
                        "preset_label": preset_cfg["label"],
                        "lora_scale": scale,
                        "raw_image_path": _fmt_path(raw_path),
                        "reused_cached": True,
                        "latency_sec": None,
                        "peak_vram_mb": None,
                    }
                )
                continue

            res = self.generate(
                prompt_2d,
                preset="2d_stylized_rpg",
                use_lora=True,
                lora_scale=scale,
                seed=int(char["seed"]),
                steps=steps,
                guidance_scale=guidance_scale,
                compose_with_preset=False,
            )
            res.image.save(raw_path)
            records.append(
                {
                    "id": char["id"],
                    "name": char["name"],
                    "short_name": char["short_name"],
                    "role": char["role"],
                    "seed": int(char["seed"]),
                    "prompt": res.prompt,
                    "eval_text": char["eval_text"],
                    "preset_key": res.preset_key,
                    "preset_label": res.preset_label,
                    "lora_scale": res.lora_scale,
                    "raw_image_path": _fmt_path(raw_path),
                    "reused_cached": False,
                    "latency_sec": res.latency_sec,
                    "peak_vram_mb": res.peak_vram_mb,
                    "allocated_vram_mb": res.allocated_vram_mb,
                    "pipeline_load_count": res.pipeline_load_count,
                }
            )
        return records

    def unload(self) -> None:
        """Bebaskan memori GPU agar modul lain (rembg/CLIP) mendapat VRAM penuh."""
        if self.pipe is not None:
            del self.pipe
            self.pipe = None
        self.lora_loaded = False
        self.active_mode = "unloaded"
        self.active_lora_scale = 0.0
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def __enter__(self) -> WayangLoRAGenerator:
        return self.load()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.unload()
