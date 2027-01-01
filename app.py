"""Aplikasi Web UI lokal Streamlit untuk studio aset game Wayang Golek LoRA."""

from __future__ import annotations

import io
import json
import os
import random
import re
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageDraw

from src.game_asset import (
    DEFAULT_CANVAS_SIZE,
    DEFAULT_FOOT_MARGIN_PX,
    DEFAULT_PORTRAIT_SIZE,
    create_rembg_session,
    process_single_character_asset,
)
from src.inference import (
    CHARACTER_ROSTER,
    DEFAULT_LORA_PATH,
    STYLE_PRESETS,
    WayangLoRAGenerator,
    build_styled_prompt,
    resolve_preset,
)

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

PROJECT_ROOT = Path(__file__).resolve().parent
LORA_FILE = PROJECT_ROOT / DEFAULT_LORA_PATH

STYLE_MODE_OPTIONS = [
    "2D Stylized RPG 0.60",
    "Puppet 0.85",
]
STYLE_MODE_TO_KEY = {
    "2D Stylized RPG 0.60": "2d_stylized_rpg",
    "Puppet 0.85": "puppet_wayang",
}

STUDIO_QUICK_PROMPTS = {
    "Gatotkaca Penjaga Langit": (
        "heroic Sundanese flying warrior Gatotkaca, gilded winged makuta crown, star batik armor"
    ),
    "Semar Penyembuh": (
        "wise Sundanese elder Semar healer holding wooden lantern staff, black batik sarong"
    ),
    "Bima Ksatria Gada": (
        "mighty Sundanese tank warrior Bima wielding gilded war club, poleng batik sash"
    ),
}

st.set_page_config(
    page_title="Wayang Golek LoRA Studio",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_studio_styles() -> None:
    """Terapkan tata letak rapi dengan palet kertas arsip hangat dan satu aksen merah wayang."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.75rem;
            padding-bottom: 2.5rem;
            max-width: 1240px;
        }
        .studio-header {
            border-bottom: 2px solid #9E2A2B;
            padding-bottom: 0.85rem;
            margin-bottom: 1.35rem;
        }
        .studio-title {
            font-family: Georgia, "Times New Roman", serif;
            font-size: clamp(1.55rem, 2.4vw, 2.1rem);
            font-weight: 700;
            color: #1E1915;
            margin: 0 0 0.25rem 0;
            line-height: 1.2;
        }
        .studio-subtitle {
            font-size: 0.96rem;
            color: #574C42;
            margin: 0;
            line-height: 1.45;
        }
        .section-heading {
            font-family: Georgia, "Times New Roman", serif;
            font-size: 1.25rem;
            font-weight: 700;
            color: #1E1915;
            margin: 0.4rem 0 0.35rem 0;
        }
        .section-lead {
            color: #574C42;
            font-size: 0.93rem;
            margin: 0 0 1rem 0;
            line-height: 1.5;
        }
        .status-chip {
            display: inline-block;
            padding: 0.2rem 0.6rem;
            border-radius: 4px;
            font-size: 0.82rem;
            font-weight: 600;
            border: 1px solid #8A7C6D;
            margin-bottom: 0.4rem;
        }
        .status-ok {
            background-color: #E8F5EC;
            color: #14532D;
            border-color: #14532D;
        }
        .status-warn {
            background-color: #FEF0E6;
            color: #7C2D12;
            border-color: #7C2D12;
        }
        .panel-note {
            background-color: #F1EAE0;
            border: 1px solid #8A7C6D;
            border-radius: 6px;
            padding: 0.85rem 1rem;
            color: #1E1915;
            font-size: 0.92rem;
            line-height: 1.5;
            margin: 0.5rem 0 1rem 0;
        }
        /* Fokus keyboard yang jelas dan target sentuh minimum 44px untuk aksesibilitas. */
        button, [role="tab"], input, select, textarea {
            min-height: 44px;
        }
        button:focus-visible, [role="tab"]:focus-visible, input:focus-visible, textarea:focus-visible {
            outline: 2px solid #9E2A2B !important;
            outline-offset: 2px !important;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.45rem;
            border-bottom: 1px solid #C8BEB0;
            flex-wrap: wrap;
        }
        .stTabs [data-baseweb="tab"] {
            padding: 0.55rem 0.95rem;
            border-radius: 4px 4px 0 0;
            color: #574C42;
            font-weight: 600;
        }
        .stTabs [aria-selected="true"] {
            color: #1E1915 !important;
            border-bottom: 3px solid #9E2A2B !important;
        }
        div[data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #C8BEB0;
            border-radius: 6px;
            padding: 0.75rem 0.9rem;
        }
        div[data-testid="stMetricLabel"] {
            color: #574C42;
        }
        div[data-testid="stMetricValue"] {
            color: #1E1915;
        }
        @media (max-width: 768px) {
            .block-container {
                padding-top: 1rem;
                padding-left: 0.85rem;
                padding-right: 0.85rem;
            }
            .stTabs [data-baseweb="tab"] {
                padding: 0.5rem 0.65rem;
                font-size: 0.88rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def get_generator(lora_path_str: str) -> WayangLoRAGenerator:
    """Simpan satu instance WayangLoRAGenerator agar model SD v1.5 tidak dimuat ganda."""
    return WayangLoRAGenerator(lora_path=Path(lora_path_str), auto_load=False)


@st.cache_resource(show_spinner=False)
def get_cached_rembg_session(model_name: str = "u2net") -> Any:
    return create_rembg_session(model_name)


@st.cache_data(show_spinner=False)
def load_json_if_exists(rel_path: str) -> dict[str, Any] | None:
    path = PROJECT_ROOT / rel_path
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_csv_if_exists(rel_path: str) -> pd.DataFrame | None:
    path = PROJECT_ROOT / rel_path
    if not path.exists():
        return None
    return pd.read_csv(path)


def make_checkerboard_preview(rgba: Image.Image, draw_foot_line: bool = False) -> Image.Image:
    """Tampilkan sprite RGBA di atas papan catur halus agar kanal alpha terlihat jelas."""
    img = rgba.convert("RGBA")
    w, h = img.size
    tile = 16
    y_idx = np.arange(h)[:, None] // tile
    x_idx = np.arange(w)[None, :] // tile
    grid = (x_idx + y_idx) % 2
    arr = np.empty((h, w, 4), dtype=np.uint8)
    arr[grid == 0] = (236, 231, 223, 255)
    arr[grid == 1] = (216, 209, 198, 255)
    composed = Image.alpha_composite(Image.fromarray(arr, mode="RGBA"), img).convert("RGB")

    if draw_foot_line:
        foot_y = h - DEFAULT_FOOT_MARGIN_PX - 1
        draw = ImageDraw.Draw(composed)
        for x in range(0, w, 12):
            draw.line((x, foot_y, min(w, x + 7), foot_y), fill=(158, 42, 43), width=2)
    return composed


def make_hud_preview(portrait_rgba: Image.Image) -> Image.Image:
    """Beri latar gelap netral tipis untuk meninjau kontras potret HUD 128x128."""
    port = portrait_rgba.convert("RGBA")
    bg = Image.new("RGBA", port.size, (34, 27, 22, 255))
    return Image.alpha_composite(bg, port).convert("RGB")


def image_to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def slugify_name(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip().lower()).strip("_")
    return cleaned[:40] if cleaned else "wayang_custom_character"


def build_single_asset_zip_bytes(
    *,
    char_name: str,
    sprite_rgba: Image.Image,
    portrait_128: Image.Image,
    silhouette: Image.Image,
    raw_rgb: Image.Image,
    placement: dict[str, Any],
    silhouette_metrics: dict[str, Any],
    generation_meta: dict[str, Any],
) -> tuple[bytes, str]:
    """Kemas satu aset kustom ke ZIP siap impor Unity & Godot di memori."""
    slug = slugify_name(char_name)
    pack_name = f"wayang_{slug}_unity_godot"
    pivot_y = placement["pivot_normalized"][1]
    godot_offset_y = -int((DEFAULT_CANVAS_SIZE / 2) - DEFAULT_FOOT_MARGIN_PX)

    manifest = {
        "pack_name": pack_name,
        "character_id": slug,
        "character_name": char_name.strip() or "Karakter Kustom",
        "sprite_size": [DEFAULT_CANVAS_SIZE, DEFAULT_CANVAS_SIZE],
        "portrait_size": [DEFAULT_PORTRAIT_SIZE, DEFAULT_PORTRAIT_SIZE],
        "sprite_mode": "RGBA",
        "placement": placement,
        "silhouette_metrics": silhouette_metrics,
        "generation": generation_meta,
    }
    guide = f"""# Panduan Impor Unity & Godot ({pack_name})

## Isi Paket
- `sprites/{slug}.png`: Sprite RGBA {DEFAULT_CANVAS_SIZE}x{DEFAULT_CANVAS_SIZE}, garis kaki rata di y={placement['target_foot_y']}.
- `portraits/{slug}_portrait_128.png`: Ikon potret HUD RGBA {DEFAULT_PORTRAIT_SIZE}x{DEFAULT_PORTRAIT_SIZE}.
- `silhouettes/{slug}_silhouette.png`: Citra uji keterbacaan siluet.
- `raw/{slug}_raw.png`: Output mentah sebelum penghapusan latar belakang.
- `manifest.json`: Metadata pivot, metrik siluet, dan parameter generasi.

## Unity (2D URP / Built-in)
1. Ekstrak folder ke `Assets/Art/WayangGolek/{pack_name}/`.
2. Atur sprite: Texture Type `Sprite (2D and UI)`, Pixels Per Unit `100`, Pivot Custom `(0.5, {pivot_y})`, Alpha Is Transparency aktif.
3. Atur potret HUD: Texture Type `Sprite (2D and UI)`, Pivot `Center (0.5, 0.5)`.

## Godot 4.x
1. Ekstrak folder ke `res://assets/wayang_golek/{pack_name}/`.
2. Impor sprite sebagai `Texture2D` (Lossless, Mipmaps aktif).
3. Pada node `Sprite2D`, aktifkan Centered dan atur `offset = Vector2(0, {godot_offset_y})`.
"""

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr(f"{pack_name}/sprites/{slug}.png", image_to_png_bytes(sprite_rgba))
        zf.writestr(f"{pack_name}/portraits/{slug}_portrait_128.png", image_to_png_bytes(portrait_128))
        zf.writestr(f"{pack_name}/silhouettes/{slug}_silhouette.png", image_to_png_bytes(silhouette))
        zf.writestr(f"{pack_name}/raw/{slug}_raw.png", image_to_png_bytes(raw_rgb))
        zf.writestr(f"{pack_name}/manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False))
        zf.writestr(f"{pack_name}/UNITY_GODOT_IMPORT_GUIDE.md", guide)

    return buf.getvalue(), f"{pack_name}.zip"


def init_session_state() -> None:
    defaults = {
        "style_mode": STYLE_MODE_OPTIONS[0],
        "lora_scale": 0.60,
        "steps": 30,
        "guidance_scale": 7.5,
        "seed": 2021,
        "remove_bg": True,
        "studio_name": "Gatotkaca Penjaga Langit",
        "studio_prompt": STUDIO_QUICK_PROMPTS["Gatotkaca Penjaga Langit"],
        "ba_result": None,
        "studio_result": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def sync_scale_from_style_mode() -> None:
    preset_key = STYLE_MODE_TO_KEY[st.session_state["style_mode"]]
    st.session_state["lora_scale"] = float(STYLE_PRESETS[preset_key]["lora_scale"])


def randomize_seed() -> None:
    st.session_state["seed"] = random.randint(1000, 99999)


def apply_studio_example(label: str, prompt_text: str) -> None:
    st.session_state["studio_name"] = label
    st.session_state["studio_prompt"] = prompt_text


def render_sidebar(generator: WayangLoRAGenerator) -> dict[str, Any]:
    """Tampilkan info GPU/VRAM dan kontrol inferensi global di sidebar."""
    with st.sidebar:
        st.markdown("### Status Perangkat & VRAM")
        cuda_ok = torch.cuda.is_available()
        if cuda_ok:
            props = torch.cuda.get_device_properties(0)
            total_mb = props.total_memory / (1024 ** 2)
            alloc_mb = torch.cuda.memory_allocated(0) / (1024 ** 2)
            peak_mb = torch.cuda.max_memory_allocated(0) / (1024 ** 2)
            st.markdown(
                f'<span class="status-chip status-ok">CUDA Aktif: {props.name}</span>',
                unsafe_allow_html=True,
            )
            c1, c2 = st.columns(2)
            c1.metric("Total VRAM", f"{total_mb:.0f} MB")
            c2.metric("Peak VRAM", f"{peak_mb:.0f} MB")
            st.caption(
                f"Alokasi saat ini: {alloc_mb:.0f} MB | "
                f"Pipeline termuat: {generator.pipeline_load_count}x "
                f"({'Aktif' if generator.pipe is not None else 'Siaga'})"
            )
            if total_mb <= 6500:
                st.caption("Optimasi 6 GB aktif: FP16, attention slicing, dan VAE slicing.")
        else:
            st.markdown(
                '<span class="status-chip status-warn">Mode CPU (CUDA tidak terdeteksi)</span>',
                unsafe_allow_html=True,
            )
            st.caption("Inferensi akan berjalan di CPU dengan durasi lebih lambat.")

        if generator.pipe is not None:
            if st.button("Bebaskan Memori VRAM", width="stretch"):
                generator.unload()
                st.rerun()

        st.divider()
        st.markdown("### Parameter Inferensi")

        style_mode = st.radio(
            "Mode Gaya",
            options=STYLE_MODE_OPTIONS,
            key="style_mode",
            on_change=sync_scale_from_style_mode,
            help="Memilih mode otomatis menyelaraskan slider LoRA scale ke nilai bawaan preset.",
        )
        preset_key = STYLE_MODE_TO_KEY[style_mode]
        st.caption(STYLE_PRESETS[preset_key]["description"])

        lora_scale = st.slider(
            "LoRA Scale",
            min_value=0.0,
            max_value=1.2,
            step=0.05,
            key="lora_scale",
            help="0.00 = Base SD v1.5 tanpa LoRA, 0.60 = 2D Stylized RPG, 0.85 = Puppet Wayang.",
        )
        steps = st.slider(
            "Inference Steps",
            min_value=15,
            max_value=50,
            step=1,
            key="steps",
        )
        guidance_scale = st.slider(
            "Guidance Scale (CFG)",
            min_value=3.0,
            max_value=12.0,
            step=0.5,
            key="guidance_scale",
        )

        seed_col, rand_col = st.columns([2, 1])
        with seed_col:
            seed = st.number_input(
                "Seed",
                min_value=0,
                max_value=999999,
                step=1,
                key="seed",
            )
        with rand_col:
            st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
            st.button("Acak", on_click=randomize_seed, width="stretch")

        remove_bg = st.toggle(
            "Hapus background (rembg RGBA)",
            key="remove_bg",
            help="Potong latar belakang ke PNG RGBA 512x512 dengan garis tapak kaki sejajar.",
        )

        st.divider()
        lora_ok = LORA_FILE.exists()
        if lora_ok:
            size_mb = LORA_FILE.stat().st_size / (1024 ** 2)
            st.caption(f"Bobot LoRA siap: {LORA_FILE.name} ({size_mb:.2f} MB)")
        else:
            st.error(f"Bobot LoRA tidak ditemukan di {DEFAULT_LORA_PATH.as_posix()}.")

    return {
        "style_mode": style_mode,
        "preset_key": preset_key,
        "lora_scale": float(lora_scale),
        "steps": int(steps),
        "guidance_scale": float(guidance_scale),
        "seed": int(seed),
        "remove_bg": bool(remove_bg),
        "lora_ok": lora_ok,
    }


def render_tab_before_after(generator: WayangLoRAGenerator, params: dict[str, Any]) -> None:
    """Tab 1: Perbandingan Base SD v1.5 vs Wayang Golek LoRA untuk 6 preset karakter RPG."""
    st.markdown('<h2 class="section-heading">Perbandingan Before vs After (1 Pipeline Tunggal)</h2>', unsafe_allow_html=True)
    st.markdown(
        '<p class="section-lead">Pilih salah satu dari 6 preset karakter RPG untuk membandingkan Base SD v1.5 '
        "dan Wayang Golek LoRA dengan seed identik tanpa memuat ulang model dasar.</p>",
        unsafe_allow_html=True,
    )

    char_labels = [f"{c['name']} ({c['role']})" for c in CHARACTER_ROSTER]
    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([2.2, 1.2, 1.3])
    with ctrl_col1:
        selected_idx = st.selectbox(
            "Preset Karakter RPG",
            options=range(len(CHARACTER_ROSTER)),
            format_func=lambda i: char_labels[i],
        )
    char = CHARACTER_ROSTER[selected_idx]

    with ctrl_col2:
        use_benchmark_seed = st.checkbox(
            f"Gunakan seed preset ({char['seed']})",
            value=True,
            help="Matikan jika ingin memakai angka seed dari sidebar.",
        )
    active_seed = int(char["seed"]) if use_benchmark_seed else params["seed"]

    with ctrl_col3:
        st.markdown("<div style='height: 1.65rem;'></div>", unsafe_allow_html=True)
        run_clicked = st.button(
            "Generate Before vs After",
            type="primary",
            width="stretch",
            disabled=not params["lora_ok"],
        )

    active_prompt = char["prompt_2d"] if params["preset_key"] == "2d_stylized_rpg" else char["prompt"]
    with st.expander("Lihat detail prompt karakter yang digunakan", expanded=False):
        st.code(active_prompt, language="text")
        st.caption(
            f"Mode aktif: {params['style_mode']} | LoRA Scale: {params['lora_scale']:.2f} | "
            f"Steps: {params['steps']} | CFG: {params['guidance_scale']:.1f} | Seed: {active_seed}"
        )

    if run_clicked:
        try:
            with st.spinner(
                f"Menjalankan inferensi Before dan After untuk {char['name']} (seed {active_seed}, 1 pipeline)..."
            ):
                pair = generator.generate_before_after(
                    active_prompt,
                    preset=params["preset_key"],
                    lora_scale=params["lora_scale"],
                    seed=active_seed,
                    steps=params["steps"],
                    guidance_scale=params["guidance_scale"],
                    compose_with_preset=False,
                )
            before_img = pair["before"].image
            after_img = pair["after"].image
            before_rgba = None
            after_rgba = None

            if params["remove_bg"]:
                with st.spinner("Menghapus background dengan rembg dan meratakan garis kaki 512x512..."):
                    rembg_sess = get_cached_rembg_session("u2net")
                    before_rgba = process_single_character_asset(before_img, session=rembg_sess)["sprite_rgba"]
                    after_rgba = process_single_character_asset(after_img, session=rembg_sess)["sprite_rgba"]

            st.session_state["ba_result"] = {
                "char_id": char["id"],
                "char_name": char["name"],
                "role": char["role"],
                "seed": active_seed,
                "style_mode": params["style_mode"],
                "lora_scale": params["lora_scale"],
                "remove_bg": params["remove_bg"],
                "before_img": before_img,
                "after_img": after_img,
                "before_rgba": before_rgba,
                "after_rgba": after_rgba,
                "before_meta": pair["before"].to_metadata(),
                "after_meta": pair["after"].to_metadata(),
            }
        except Exception as exc:
            st.error(
                f"Inferensi gagal dijalankan: {exc}. "
                "Periksa ketersediaan VRAM GPU di sidebar atau tekan Bebaskan Memori VRAM lalu coba lagi."
            )

    live_res = st.session_state.get("ba_result")
    if live_res is not None and live_res["char_id"] == char["id"]:
        st.markdown(
            f'<div class="panel-note"><strong>Hasil Inferensi Langsung:</strong> {live_res["char_name"]} '
            f'(seed {live_res["seed"]}, mode {live_res["style_mode"]}, scale {live_res["lora_scale"]:.2f}). '
            f'Pipeline dimuat {live_res["after_meta"]["pipeline_load_count"]}x tanpa reload model ganda.</div>',
            unsafe_allow_html=True,
        )
        col_l, col_r = st.columns(2, gap="large")
        with col_l:
            st.markdown("#### Before: Base SD v1.5 (scale=0.00)")
            show_l = (
                make_checkerboard_preview(live_res["before_rgba"], draw_foot_line=True)
                if live_res["remove_bg"] and live_res["before_rgba"] is not None
                else live_res["before_img"]
            )
            st.image(show_l, width="stretch")
            st.caption(
                f"Latensi: {live_res['before_meta']['latency_sec']:.2f} dtk | "
                f"Peak VRAM: {live_res['before_meta']['peak_vram_mb']:.0f} MB"
            )
        with col_r:
            st.markdown(f"#### After: Wayang Golek LoRA (scale={live_res['lora_scale']:.2f})")
            show_r = (
                make_checkerboard_preview(live_res["after_rgba"], draw_foot_line=True)
                if live_res["remove_bg"] and live_res["after_rgba"] is not None
                else live_res["after_img"]
            )
            st.image(show_r, width="stretch")
            st.caption(
                f"Latensi: {live_res['after_meta']['latency_sec']:.2f} dtk | "
                f"Peak VRAM: {live_res['after_meta']['peak_vram_mb']:.0f} MB"
            )
        return

    # Tampilkan hasil benchmark tersimpan sebagai pratinjau awal sebelum pengguna menekan Generate.
    eval_data = load_json_if_exists("outputs/logs/evaluation_results.json")
    before_path = PROJECT_ROOT / f"outputs/comparisons/{char['id']}_before_base.png"
    after_path = PROJECT_ROOT / f"outputs/comparisons/{char['id']}_after_lora.png"
    after_2d_path = PROJECT_ROOT / f"game/assets/after_2d/raw/{char['id']}_after_2d_raw.png"
    before_spr_path = PROJECT_ROOT / f"game/assets/before/sprites/{char['id']}.png"
    after_spr_path = PROJECT_ROOT / f"game/assets/after/sprites/{char['id']}.png"
    after_2d_spr_path = PROJECT_ROOT / f"game/assets/after_2d/sprites/{char['id']}.png"

    if before_path.exists() and after_path.exists():
        st.markdown(
            '<div class="panel-note">Menampilkan arsip perbandingan tersimpan untuk karakter terpilih. '
            "Klik <strong>Generate Before vs After</strong> di atas untuk menjalankan inferensi baru langsung "
            "sesuai slider sidebar.</div>",
            unsafe_allow_html=True,
        )
        rec = None
        if eval_data is not None:
            rec = next((r for r in eval_data.get("per_prompt", []) if r["id"] == char["id"]), None)

        use_2d_saved = params["preset_key"] == "2d_stylized_rpg" and after_2d_path.exists()
        col_l, col_r = st.columns(2, gap="large")
        with col_l:
            st.markdown("#### Before: Base SD v1.5 (Arsip Evaluasi)")
            if params["remove_bg"] and before_spr_path.exists():
                st.image(make_checkerboard_preview(Image.open(before_spr_path), draw_foot_line=True), width="stretch")
            else:
                st.image(str(before_path), width="stretch")
            if rec is not None:
                st.caption(
                    f"Wayang Style: {rec['base_metrics']['wayang_style_similarity']:.1f} | "
                    f"CLIP Text: {rec['base_metrics']['clip_text_score']:.1f} | Seed: {rec['seed']}"
                )

        with col_r:
            if use_2d_saved:
                st.markdown("#### After: 2D Stylized RPG (scale=0.60, Arsip)")
                if params["remove_bg"] and after_2d_spr_path.exists():
                    st.image(make_checkerboard_preview(Image.open(after_2d_spr_path), draw_foot_line=True), width="stretch")
                else:
                    st.image(str(after_2d_path), width="stretch")
                st.caption(f"Preset 2D Stylized RPG (scale=0.60) | Seed: {char['seed']}")
            else:
                st.markdown("#### After: Puppet Wayang LoRA (scale=0.85, Arsip)")
                if params["remove_bg"] and after_spr_path.exists():
                    st.image(make_checkerboard_preview(Image.open(after_spr_path), draw_foot_line=True), width="stretch")
                else:
                    st.image(str(after_path), width="stretch")
                if rec is not None:
                    delta = rec["lora_metrics"]["wayang_style_similarity"] - rec["base_metrics"]["wayang_style_similarity"]
                    st.caption(
                        f"Wayang Style: {rec['lora_metrics']['wayang_style_similarity']:.1f} ({delta:+.1f}) | "
                        f"CLIP Text: {rec['lora_metrics']['clip_text_score']:.1f} | Seed: {rec['seed']}"
                    )
    else:
        st.info(
            "Belum ada gambar perbandingan tersimpan untuk karakter ini. "
            "Klik Generate Before vs After untuk membuat pasangan baru di GPU lokal."
        )


def render_tab_asset_studio(generator: WayangLoRAGenerator, params: dict[str, Any]) -> None:
    """Tab 2: Studio aset kustom (prompt bebas -> sprite RGBA 512px, HUD 128px, ZIP Unity/Godot)."""
    st.markdown('<h2 class="section-heading">Game Asset Studio (Prompt Kustom ke Paket Unity & Godot)</h2>', unsafe_allow_html=True)
    st.markdown(
        '<p class="section-lead">Tulis deskripsi karakter RPG sendiri, hasilkan sprite transparan 512x512 '
        "dengan garis kaki sejajar dan ikon HUD 128x128, lalu unduh paket ZIP siap pakai.</p>",
        unsafe_allow_html=True,
    )

    q_cols = st.columns(len(STUDIO_QUICK_PROMPTS))
    for col, (label, prompt_text) in zip(q_cols, STUDIO_QUICK_PROMPTS.items()):
        with col:
            st.button(
                f"Isi contoh: {label}",
                on_click=apply_studio_example,
                args=(label, prompt_text),
                width="stretch",
            )

    in_col1, in_col2 = st.columns([1.15, 2.35], gap="medium")
    with in_col1:
        char_name = st.text_input(
            "Nama Karakter",
            key="studio_name",
            placeholder="Contoh: Gatotkaca Penjaga Langit",
        )
        auto_compose = st.checkbox(
            "Terapkan template gaya & trigger wynggolek_sunda otomatis",
            value=True,
            help="Menambahkan trigger token dan arahan gaya dari preset aktif di sidebar secara otomatis.",
        )
        show_foot_guide = st.checkbox(
            "Tampilkan garis panduan tapak kaki (y=495)",
            value=True,
        )
        gen_studio_clicked = st.button(
            "Generate Aset Game",
            type="primary",
            width="stretch",
            disabled=not params["lora_ok"],
        )

    with in_col2:
        user_prompt = st.text_area(
            "Deskripsi Karakter (Prompt)",
            key="studio_prompt",
            height=138,
            placeholder="Jelaskan arketipe karakter, senjata, mahkota, warna batik, dan pose berdiri penuh...",
        )

    if gen_studio_clicked:
        if not user_prompt.strip():
            st.warning("Isi deskripsi karakter terlebih dahulu sebelum menjalankan generasi.")
        else:
            try:
                final_prompt, final_neg = (
                    build_styled_prompt(user_prompt, preset=params["preset_key"])
                    if auto_compose
                    else (user_prompt.strip(), resolve_preset(params["preset_key"])["negative_prompt"])
                )
                with st.spinner(
                    f"Menghasilkan gambar 512x512 dengan preset {params['style_mode']} (scale {params['lora_scale']:.2f})..."
                ):
                    res = generator.generate(
                        final_prompt,
                        preset=params["preset_key"],
                        use_lora=params["lora_scale"] > 0.0,
                        lora_scale=params["lora_scale"],
                        negative_prompt=final_neg,
                        seed=params["seed"],
                        steps=params["steps"],
                        guidance_scale=params["guidance_scale"],
                        compose_with_preset=False,
                    )

                with st.spinner("Memproses potongan RGBA 512x512 (rembg), potret HUD 128x128, siluet, dan paket ZIP..."):
                    if params["remove_bg"]:
                        rembg_sess = get_cached_rembg_session("u2net")
                        asset = process_single_character_asset(res.image, session=rembg_sess)
                    else:
                        rgba_full = res.image.convert("RGBA")
                        asset = {
                            "sprite_rgba": rgba_full,
                            "portrait_128": rgba_full.crop((96, 0, 416, 320)).resize(
                                (DEFAULT_PORTRAIT_SIZE, DEFAULT_PORTRAIT_SIZE), Image.Resampling.LANCZOS
                            ),
                            "silhouette": Image.new("RGBA", rgba_full.size, (20, 24, 32, 255)),
                            "placement": {
                                "canvas_size": DEFAULT_CANVAS_SIZE,
                                "foot_margin_px": 0,
                                "target_foot_y": DEFAULT_CANVAS_SIZE - 1,
                                "actual_foot_y": DEFAULT_CANVAS_SIZE - 1,
                                "foot_deviation_px": 0,
                                "pivot_normalized": [0.5, 0.0],
                            },
                            "silhouette_metrics": {
                                "foreground_coverage_pct": 100.0,
                                "transparent_bg_pct": 0.0,
                                "border_touch_ratio": 1.0,
                                "foot_deviation_px": 0,
                                "silhouette_pass": False,
                                "readiness_score": 0.0,
                            },
                        }

                    zip_bytes, zip_filename = build_single_asset_zip_bytes(
                        char_name=char_name,
                        sprite_rgba=asset["sprite_rgba"],
                        portrait_128=asset["portrait_128"],
                        silhouette=asset["silhouette"],
                        raw_rgb=res.image,
                        placement=asset["placement"],
                        silhouette_metrics=asset["silhouette_metrics"],
                        generation_meta=res.to_metadata(),
                    )

                st.session_state["studio_result"] = {
                    "char_name": char_name.strip() or "Karakter Kustom",
                    "raw_rgb": res.image,
                    "sprite_rgba": asset["sprite_rgba"],
                    "portrait_128": asset["portrait_128"],
                    "silhouette": asset["silhouette"],
                    "placement": asset["placement"],
                    "silhouette_metrics": asset["silhouette_metrics"],
                    "meta": res.to_metadata(),
                    "remove_bg": params["remove_bg"],
                    "zip_bytes": zip_bytes,
                    "zip_filename": zip_filename,
                }
            except Exception as exc:
                st.error(
                    f"Gagal membuat aset kustom: {exc}. "
                    "Coba turunkan steps atau bebaskan memori VRAM dari sidebar lalu ulangi."
                )

    studio_res = st.session_state.get("studio_result")
    if studio_res is None:
        st.markdown(
            '<div class="panel-note"><strong>Belum ada aset kustom pada sesi ini.</strong> '
            "Ketik prompt karakter atau pilih salah satu tombol contoh di atas, lalu tekan "
            "<strong>Generate Aset Game</strong> untuk menghasilkan sprite RGBA 512px, ikon HUD 128px, "
            "uji siluet, dan file ZIP Unity/Godot.</div>",
            unsafe_allow_html=True,
        )
        return

    st.divider()
    sm = studio_res["silhouette_metrics"]
    meta = studio_res["meta"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Readiness Score", f"{sm['readiness_score']:.1f}/100")
    m2.metric("Status Siluet", "PASS" if sm["silhouette_pass"] else "PERLU CEK")
    m3.metric("Deviasi Kaki", f"{sm['foot_deviation_px']} px")
    m4.metric("Latensi / Peak VRAM", f"{meta['latency_sec']:.2f}s | {meta['peak_vram_mb']:.0f} MB")

    out_c1, out_c2, out_c3 = st.columns([1.45, 0.95, 1.0], gap="medium")
    with out_c1:
        st.markdown(f"#### Sprite RGBA 512x512: {studio_res['char_name']}")
        preview_sprite = (
            make_checkerboard_preview(studio_res["sprite_rgba"], draw_foot_line=show_foot_guide)
            if studio_res["remove_bg"]
            else studio_res["raw_rgb"]
        )
        st.image(preview_sprite, width="stretch")
        if not studio_res["remove_bg"]:
            st.caption("Toggle hapus background sedang mati; aktifkan di sidebar untuk menghasilkan sprite RGBA transparan.")

    with out_c2:
        st.markdown("#### Ikon HUD 128x128")
        st.image(make_hud_preview(studio_res["portrait_128"]), width=168)
        st.caption("Format ekspor: 128x128 PNG RGBA transparan.")
        st.markdown("#### Uji Siluet")
        st.image(studio_res["silhouette"].convert("RGB"), width="stretch")

    with out_c3:
        st.markdown("#### Unduh Aset Game")
        st.download_button(
            label="Download ZIP Unity & Godot",
            data=studio_res["zip_bytes"],
            file_name=studio_res["zip_filename"],
            mime="application/zip",
            type="primary",
            width="stretch",
        )
        slug = slugify_name(studio_res["char_name"])
        st.download_button(
            label="Download Sprite RGBA 512px",
            data=image_to_png_bytes(studio_res["sprite_rgba"]),
            file_name=f"{slug}_512_rgba.png",
            mime="image/png",
            width="stretch",
        )
        st.download_button(
            label="Download Potret HUD 128px",
            data=image_to_png_bytes(studio_res["portrait_128"]),
            file_name=f"{slug}_portrait_128.png",
            mime="image/png",
            width="stretch",
        )
        st.caption(
            f"Coverage foreground: {sm['foreground_coverage_pct']:.1f}% | "
            f"Border clutter: {sm['border_touch_ratio']:.4f} | "
            f"Pivot Unity: {tuple(studio_res['placement']['pivot_normalized'])}"
        )

    with st.expander("Prompt final dan gambar mentah (RGB)", expanded=False):
        st.code(meta["prompt"], language="text")
        st.image(studio_res["raw_rgb"], width=320)


def render_tab_readiness_mockups() -> None:
    """Tab 3: Metrik kelayakan game, kohesi roster, border clutter, mockup, dan perbandingan mode."""
    st.markdown('<h2 class="section-heading">Uji Kelayakan Game, Kohesi Roster, & Mockup Demo</h2>', unsafe_allow_html=True)
    st.markdown(
        '<p class="section-lead">Audit kesiapan aset sprite 512x512 RGBA dan HUD 128x128 pada 6 karakter RPG '
        "untuk membandingkan Base SD v1.5, Puppet Wayang (0.85), dan 2D Stylized RPG (0.60).</p>",
        unsafe_allow_html=True,
    )

    readiness = load_json_if_exists("outputs/logs/game_readiness_metrics.json")
    mode_2d = load_json_if_exists("outputs/logs/game_2d_mode_metrics.json")

    if readiness is None:
        st.error(
            "File outputs/logs/game_readiness_metrics.json belum ditemukan. "
            "Jalankan notebooks/03_sprite_dan_demo.ipynb terlebih dahulu untuk menghasilkan metrik dan mockup."
        )
        return

    modes = readiness["modes"]
    before_m = modes["before"]
    after_m = modes["after"]
    after2d_m = modes["after_2d"]
    deltas = readiness["comparison_deltas_after_vs_before"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Kohesi Roster (CLIP)",
        f"{after_m['clip_roster_metrics']['roster_style_consistency_mean']:.2f}",
        delta=f"{deltas['roster_style_consistency_gain']:+.2f} vs Before",
    )
    k2.metric(
        "Wayang Style Sim",
        f"{after_m['clip_roster_metrics']['avg_wayang_style_similarity']:.2f}",
        delta=f"{deltas['wayang_style_similarity_gain']:+.2f} vs Before",
    )
    k3.metric(
        "Border Clutter (After)",
        f"{after_m['asset_summary']['avg_border_touch_ratio']:.4f}",
        delta="0.0000 bersih",
        delta_color="off",
    )
    k4.metric(
        "Lulus Siluet & Kaki",
        f"{after_m['asset_summary']['silhouette_pass_count']}/6",
        delta=f"Dev maks {after_m['asset_summary']['max_foot_deviation_px']} px",
        delta_color="off",
    )

    summary_rows = []
    for label, block in (
        ("Before: Base SD v1.5 (0.00)", before_m),
        ("After: Puppet Wayang (0.85)", after_m),
        ("After: 2D Stylized RPG (0.60)", after2d_m),
    ):
        clip_b = block["clip_roster_metrics"]
        as_b = block["asset_summary"]
        summary_rows.append(
            {
                "Mode": label,
                "Kohesi Roster (CLIP)": clip_b["roster_style_consistency_mean"],
                "Std Roster": clip_b["roster_style_consistency_std"],
                "Kohesi Centroid": clip_b["roster_centroid_cohesion_mean"],
                "Wayang Style Sim": clip_b["avg_wayang_style_similarity"],
                "CLIP Text Score": clip_b["avg_clip_text_score"],
                "Border Clutter": as_b["avg_border_touch_ratio"],
                "Deviasi Kaki Maks (px)": as_b["max_foot_deviation_px"],
                "Readiness": as_b["avg_readiness_score"],
                "Lulus Siluet": f"{as_b['silhouette_pass_count']}/6",
            }
        )
    st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)

    if mode_2d is not None:
        tel = mode_2d["inference_telemetry"]
        st.caption(
            f"Telemetri mode 2D Stylized RPG (scale=0.60) di RTX 3060 6 GB: "
            f"load pipeline {tel['single_pipeline_load_count']}x, "
            f"latensi rata-rata {tel['avg_latency_sec']} dtk, "
            f"Peak VRAM {tel['max_peak_vram_mb']} MB."
        )

    st.divider()
    st.markdown("### Mockup Game: Character Select & Battle Scene")
    cs_path = PROJECT_ROOT / "outputs/plots/mockup_character_select_before_vs_after.png"
    if cs_path.exists():
        st.image(str(cs_path), caption="Mockup Character Select: Before vs Puppet Wayang (0.85) vs 2D Stylized RPG (0.60)", width="stretch")

    battle_choice = st.radio(
        "Pilih tampilan Battle Scene",
        options=["Puppet Wayang (scale=0.85)", "2D Stylized RPG (scale=0.60)"],
        horizontal=True,
    )
    battle_file = (
        PROJECT_ROOT / "outputs/plots/mockup_battle_scene_puppet.png"
        if battle_choice.startswith("Puppet")
        else PROJECT_ROOT / "outputs/plots/mockup_battle_scene_2d_rpg.png"
    )
    if battle_file.exists():
        st.image(str(battle_file), caption=f"Mockup Battle Scene: {battle_choice}", width="stretch")

    st.divider()
    st.markdown("### Perbandingan Mode, Kohesi CLIP, & Audit Siluet")
    dash_path = PROJECT_ROOT / "outputs/plots/game_readiness_dashboard.png"
    if dash_path.exists():
        st.image(str(dash_path), caption="Matriks konsistensi CLIP 6x6 per mode dan ringkasan kelayakan game", width="stretch")

    inspect_mode_labels = {
        "after": "After: Puppet Wayang (0.85)",
        "after_2d": "After: 2D Stylized RPG (0.60)",
        "before": "Before: Base SD v1.5 (0.00)",
    }
    inspect_mode = st.selectbox(
        "Rincian metrik per karakter untuk mode",
        options=list(inspect_mode_labels.keys()),
        format_func=lambda key: inspect_mode_labels[key],
    )
    sel_block = modes[inspect_mode]
    clip_map = {c["id"]: c for c in sel_block["clip_roster_metrics"]["per_character"]}
    char_rows = []
    for ch in sel_block["characters"]:
        sm = ch["silhouette_metrics"]
        cm = clip_map.get(ch["id"], {})
        char_rows.append(
            {
                "Karakter": ch["name"],
                "Peran": ch["role"],
                "Coverage (%)": sm["foreground_coverage_pct"],
                "Border Clutter": sm["border_touch_ratio"],
                "Dev Kaki (px)": sm["foot_deviation_px"],
                "Distinctiveness": sm["contour_distinctiveness"],
                "Readiness": sm["readiness_score"],
                "Siluet": "PASS" if sm["silhouette_pass"] else "CHECK",
                "Wayang Style": cm.get("wayang_style_similarity"),
                "Peer Sim": cm.get("mean_peer_similarity"),
            }
        )
    st.dataframe(pd.DataFrame(char_rows), width="stretch", hide_index=True)

    with st.expander("Audit potongan RGBA (rembg), garis kaki, HUD 128x128, & demo switch preset", expanded=False):
        for rel_img, cap in (
            ("outputs/plots/silhouette_alignment_audit.png", "Audit potongan RGBA, alignment kaki y=495, dan siluet 6 karakter"),
            ("outputs/plots/hud_portraits_128_showcase.png", "Perbandingan 18 ikon potret HUD 128x128 RGBA"),
            ("outputs/comparisons/preset_switch_demo.png", "Demo switch 1 pipeline tunggal: Before vs 2D RPG 0.60 vs Puppet 0.85"),
        ):
            p = PROJECT_ROOT / rel_img
            if p.exists():
                st.image(str(p), caption=cap, width="stretch")

    st.markdown("### Unduh Paket Roster 6 Karakter (Unity & Godot ZIP)")
    zip_specs = [
        ("Paket Puppet Wayang (0.85)", "outputs/game_assets/wayang_golek_puppet_unity_godot.zip"),
        ("Paket 2D Stylized RPG (0.60)", "outputs/game_assets/wayang_golek_2d_rpg_unity_godot.zip"),
        ("Paket Before Base (0.00)", "outputs/game_assets/wayang_golek_before_base_unity_godot.zip"),
    ]
    z_cols = st.columns(3)
    for col, (label, rel_zip) in zip(z_cols, zip_specs):
        zp = PROJECT_ROOT / rel_zip
        with col:
            if zp.exists():
                size_kb = zp.stat().st_size / 1024.0
                st.download_button(
                    label=f"{label} ({size_kb:.0f} KB)",
                    data=zp.read_bytes(),
                    file_name=zp.name,
                    mime="application/zip",
                    width="stretch",
                )
            else:
                st.caption(f"Belum tersedia: {zp.name}")


def render_tab_training_clip() -> None:
    """Tab 4: EDA Peran 1, kurva loss, progres Step 0-800, dan evaluasi CLIP Peran 2."""
    st.markdown('<h2 class="section-heading">Dataset EDA, Kurva Training LoRA, & Evaluasi CLIP (Peran 1 & 2)</h2>', unsafe_allow_html=True)
    st.markdown(
        '<p class="section-lead">Ringkasan data terverifikasi dari kurasi 61 foto museum Wayang Golek (Peran 1), '
        "fine-tuning LoRA 800 step (Peran 2), dan skor kuantitatif CLIP Before vs After.</p>",
        unsafe_allow_html=True,
    )

    ds_meta = load_json_if_exists("data/metadata/dataset_analysis.json")
    train_sum = load_json_if_exists("outputs/logs/training_summary_wayang_golek_r16.json")
    eval_res = load_json_if_exists("outputs/logs/evaluation_results.json")
    train_csv = load_csv_if_exists("outputs/logs/training_log_wayang_golek_r16.csv")

    if ds_meta is None and train_sum is None and eval_res is None:
        st.error("Log Peran 1 dan Peran 2 tidak ditemukan di data/metadata/ maupun outputs/logs/.")
        return

    # Bagian 1: Ringkasan & EDA Peran 1.
    st.markdown("### 1. Dataset & EDA Wayang Golek (Peran 1)")
    if ds_meta is not None:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Sampel Siap Latih", f"{ds_meta['counts']['processed_total']} gambar")
        c2.metric("Sumber Museum Terbuka", f"{len(ds_meta['distributions']['by_source'])} museum")
        c3.metric("Padding Tanpa Crop", f"{ds_meta['counts']['padding_applied_count']} gambar")
        c4.metric("Cakupan Trigger Token", f"{ds_meta['caption_stats']['trigger_token_coverage'] * 100:.0f}%")

    eda_path = PROJECT_ROOT / "outputs/plots/dataset_eda.png"
    if eda_path.exists():
        st.image(str(eda_path), caption="Grafik EDA 6 panel dataset Wayang Golek Jawa Barat (Peran 1)", width="stretch")
    else:
        st.warning("Grafik outputs/plots/dataset_eda.png tidak ditemukan.")

    preview_grid = PROJECT_ROOT / "outputs/plots/dataset_preview_grid.png"
    if preview_grid.exists():
        with st.expander("Lihat preview grid 24 sampel dataset 512x512 terproses", expanded=False):
            st.image(str(preview_grid), caption="Preview 24 sampel dataset studio 512x512 tanpa crop", width="stretch")

    st.divider()

    # Bagian 2: Kurva Loss & Progres Step 0-800 Peran 2.
    st.markdown("### 2. Fine-Tuning LoRA SD v1.5 & Progres Step 0 sampai 800 (Peran 2)")
    if train_sum is not None:
        t1, t2, t3, t4 = st.columns(4)
        t1.metric("LoRA Rank / Alpha", f"r={train_sum['lora_rank']}, a={train_sum['lora_alpha']}")
        t2.metric("Parameter Dilatih", f"{train_sum['trainable_pct']:.2f}%", delta=f"{train_sum['lora_weight_size_mb']:.2f} MB", delta_color="off")
        t3.metric("Penurunan Epoch Loss", f"{train_sum['epoch_loss_reduction_pct']:.1f}%", delta=f"{train_sum['initial_epoch_avg_loss']:.4f} -> {train_sum['final_epoch_avg_loss']:.4f}", delta_color="off")
        t4.metric("Training Steps / VRAM", f"{train_sum['max_train_steps']} step", delta=f"Peak {train_sum['peak_vram_mb']:.0f} MB", delta_color="off")

    loss_plot = PROJECT_ROOT / "outputs/plots/training_loss_wayang_golek_r16.png"
    if loss_plot.exists():
        st.image(str(loss_plot), caption="Kurva Min-SNR Weighted MSE Loss dan Cosine Learning Rate (800 step)", width="stretch")

    prog_plot = PROJECT_ROOT / "outputs/validation/training_progression_wayang_golek_r16.png"
    if prog_plot.exists():
        st.image(str(prog_plot), caption="Progres visual validasi Step 0, 200, 400, 600, hingga 800 dengan seed identik", width="stretch")

    if train_csv is not None:
        with st.expander("Lihat log CSV training (ringkasan tiap 100 step)", expanded=False):
            sampled = train_csv[(train_csv["step"] == 1) | (train_csv["step"] % 100 == 0)]
            st.dataframe(sampled, width="stretch", hide_index=True)

    st.divider()

    # Bagian 3: Evaluasi Kuantitatif CLIP Before vs After.
    st.markdown("### 3. Evaluasi Kuantitatif CLIP & LoRA Scale Sweep (Peran 2)")
    if eval_res is not None:
        e1, e2, e3 = st.columns(3)
        e1.metric(
            "Rata-rata Wayang Style Similarity",
            f"{eval_res['avg_lora_style_similarity']:.2f}",
            delta=f"{eval_res['avg_style_gain']:+.2f} dari {eval_res['avg_base_style_similarity']:.2f}",
        )
        e2.metric(
            "Rata-rata CLIP Text Score",
            f"{eval_res['avg_lora_clip_text_score']:.2f}",
            delta=f"{eval_res['avg_text_gain']:+.2f} dari {eval_res['avg_base_clip_text_score']:.2f}",
        )
        e3.metric(
            "Latensi Evaluasi (Base vs LoRA)",
            f"{eval_res['avg_lora_latency_sec']:.2f} dtk",
            delta=f"Base {eval_res['avg_base_latency_sec']:.2f} dtk",
            delta_color="off",
        )

        clip_rows = [
            {
                "Karakter": r["id"],
                "Base Style": r["base_metrics"]["wayang_style_similarity"],
                "LoRA Style": r["lora_metrics"]["wayang_style_similarity"],
                "Gain Style": round(r["lora_metrics"]["wayang_style_similarity"] - r["base_metrics"]["wayang_style_similarity"], 2),
                "Base Text": r["base_metrics"]["clip_text_score"],
                "LoRA Text": r["lora_metrics"]["clip_text_score"],
                "Gain Text": round(r["lora_metrics"]["clip_text_score"] - r["base_metrics"]["clip_text_score"], 2),
            }
            for r in eval_res["per_prompt"]
        ]
        st.dataframe(pd.DataFrame(clip_rows), width="stretch", hide_index=True)

    eval_plot = PROJECT_ROOT / "outputs/plots/evaluation_metrics.png"
    if eval_plot.exists():
        st.image(str(eval_plot), caption="Perbandingan skor CLIP Style Similarity dan Text-Image Alignment (Peran 2)", width="stretch")

    sweep_plot = PROJECT_ROOT / "outputs/comparisons/lora_scale_sweep.png"
    if sweep_plot.exists():
        st.image(str(sweep_plot), caption="LoRA Scale Sweep (0.0 sampai 1.1) untuk mengontrol intensitas gaya Wayang Golek", width="stretch")

    grid_plot = PROJECT_ROOT / "outputs/comparisons/before_vs_after_grid.png"
    if grid_plot.exists():
        with st.expander("Lihat grid lengkap Before vs After 6 karakter (Peran 2)", expanded=False):
            st.image(str(grid_plot), caption="Grid perbandingan lengkap 6 karakter Base SD v1.5 vs Wayang Golek LoRA", width="stretch")


def main() -> None:
    inject_studio_styles()
    init_session_state()

    generator = get_generator(str(LORA_FILE))
    params = render_sidebar(generator)

    st.markdown(
        """
        <div class="studio-header">
            <h1 class="studio-title">Wayang Golek Jawa Barat: LoRA Game Asset Studio</h1>
            <p class="studio-subtitle">
                Generator aset karakter RPG lokal berbasis Stable Diffusion v1.5 + LoRA (r=16),
                ekspor sprite RGBA 512x512 dan potret HUD 128x128 untuk Unity & Godot.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Before vs After",
            "Game Asset Studio",
            "Uji Kelayakan Game & Mockup",
            "Kurva Training & Evaluasi CLIP",
        ]
    )

    with tab1:
        render_tab_before_after(generator, params)
    with tab2:
        render_tab_asset_studio(generator, params)
    with tab3:
        render_tab_readiness_mockups()
    with tab4:
        render_tab_training_clip()


if __name__ == "__main__":
    main()
