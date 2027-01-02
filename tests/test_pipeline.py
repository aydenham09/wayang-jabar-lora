"""Unit test dan verifikasi integritas artefak untuk seluruh modul wayang-jabar-lora."""

from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from diffusers import DDPMScheduler
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from prompts.record_prompt import append_prompt_entry, load_prompt_entries
from src.dataset_prep import compute_chroma_p90, is_color_studio_image, is_open_license
from src.game_asset import create_hud_portrait, generate_silhouette, normalize_sprite_canvas
from src.inference import build_styled_prompt, list_style_presets, resolve_preset
from src.lora_trainer import compute_snr, load_metadata_jsonl


def test_dataset_color_filter_and_open_license_rules() -> None:
    """Pastikan foto berwarna berlatar putih lolos Chroma p90 dan lisensi tertutup ditolak."""
    studio_color = np.full((400, 400, 3), 255, dtype=np.uint8)
    studio_color[60:340, 140:260, :] = (165, 90, 45)
    gray = np.full((400, 400, 3), 128, dtype=np.uint8)
    too_small = np.full((128, 128, 3), 128, dtype=np.uint8)

    im_color = Image.fromarray(studio_color)
    im_gray = Image.fromarray(gray)

    assert compute_chroma_p90(im_color) >= 10.0
    assert compute_chroma_p90(im_gray) < 10.0
    assert is_color_studio_image(im_color)[0] is True
    assert is_color_studio_image(im_gray)[0] is False
    assert is_color_studio_image(Image.fromarray(too_small))[0] is False

    assert is_open_license("CC BY 4.0")[0] is True
    assert is_open_license("CC BY-SA 3.0")[0] is True
    assert is_open_license("All rights reserved")[0] is False


def test_processed_dataset_61_images_and_metadata_jsonl() -> None:
    """Verifikasi seluruh 61 gambar 512x512 RGB dan metadata.jsonl hasil Peran 1."""
    processed_dir = PROJECT_ROOT / "data/processed"
    jsonl_path = processed_dir / "metadata.jsonl"
    assert jsonl_path.exists()

    rows = load_metadata_jsonl(jsonl_path)
    assert len(rows) == 61
    seen = set()
    for row in rows:
        fname = row["file_name"]
        assert fname not in seen
        seen.add(fname)
        assert "wynggolek_sunda" in row["text"]
        img_p = processed_dir / fname
        assert img_p.exists()
        with Image.open(img_p) as im:
            assert im.size == (512, 512) and im.mode == "RGB"


def test_training_config_and_min_snr_monotonicity() -> None:
    """Verifikasi konfigurasi YAML Peran 2 dan monotonisitas fungsi compute_snr."""
    cfg = yaml.safe_load((PROJECT_ROOT / "configs/train_lora_sd15.yaml").read_text(encoding="utf-8"))
    assert cfg["lora"]["rank"] == 16
    assert cfg["lora"]["alpha"] == 16
    assert cfg["training"]["mixed_precision"] == "fp16"
    assert cfg["dataset"]["resolution"] == 512
    assert len(cfg["validation"]["prompts"]) >= 4

    scheduler = DDPMScheduler(num_train_timesteps=1000)
    t = torch.tensor([10, 500, 950], dtype=torch.long)
    snr = compute_snr(scheduler, t)
    assert snr.shape == (3,)
    assert torch.all(torch.isfinite(snr))
    assert snr[0] > snr[1] > snr[2]


def test_trained_lora_safetensors_and_clip_evaluation_results() -> None:
    """Verifikasi 256 tensor LoRA finite tanpa '.default.' dan skor evaluasi CLIP meningkat."""
    from safetensors.torch import load_file

    lora_file = PROJECT_ROOT / "outputs/lora_weights/wayang_golek_r16/pytorch_lora_weights.safetensors"
    assert lora_file.exists()
    sd = load_file(str(lora_file))
    assert len(sd) == 256
    for k, tensor in sd.items():
        assert ".default." not in k, f"Key LoRA mengandung sufiks .default.: {k}"
        assert torch.isfinite(tensor).all(), f"Tensor non-finite pada {k}"

    ev = json.loads((PROJECT_ROOT / "outputs/logs/evaluation_results.json").read_text(encoding="utf-8"))
    assert ev["reference_dataset_count"] == 61
    assert ev["avg_lora_style_similarity"] > ev["avg_base_style_similarity"]
    assert ev["avg_lora_clip_text_score"] > ev["avg_base_clip_text_score"]


def test_inference_style_presets_and_prompt_builder() -> None:
    """Verifikasi preset gaya 2D Stylized RPG (0.60) dan Puppet Wayang (0.85) di Peran 3."""
    presets = list_style_presets()
    assert len(presets) >= 2
    p_2d = resolve_preset("2d_stylized_rpg")
    p_pup = resolve_preset("puppet_wayang")
    assert p_2d["lora_scale"] == pytest.approx(0.60, abs=0.05)
    assert p_pup["lora_scale"] == pytest.approx(0.85, abs=0.05)

    prompt, neg_prompt = build_styled_prompt("Sundanese archer hero", preset="2d_stylized_rpg")
    assert "wynggolek_sunda" in prompt
    assert len(neg_prompt) > 10


def test_game_asset_sprite_normalization_hud_and_silhouette() -> None:
    """Verifikasi normalisasi kanvas RGBA 512px, ikon HUD 128px, dan siluet hitam."""
    rgba = Image.new("RGBA", (512, 512), (0, 0, 0, 0))
    arr = np.array(rgba)
    arr[70:460, 180:330] = [180, 50, 40, 255]
    rgba = Image.fromarray(arr, mode="RGBA")

    sprite, meta = normalize_sprite_canvas(rgba, canvas_size=512)
    assert sprite.size == (512, 512) and sprite.mode == "RGBA"
    assert sprite.getpixel((5, 5))[3] == 0
    assert isinstance(meta, dict)

    portrait = create_hud_portrait(sprite, size=128)
    assert portrait.size == (128, 128) and portrait.mode == "RGBA"

    sil = generate_silhouette(sprite)
    assert sil.size == (512, 512)


def test_playable_game_assets_and_unity_godot_zips() -> None:
    """Verifikasi seluruh 36 aset RGBA game (3 mode) dan 3 paket ZIP Unity/Godot valid."""
    game_dir = PROJECT_ROOT / "game"
    for fname in ("index.html", "style.css", "game.js"):
        assert (game_dir / fname).exists()

    ids = [
        "01_arjuna_archer",
        "02_cepot_rogue",
        "03_rahwana_boss",
        "04_sinta_mage",
        "05_hanoman_guardian",
        "06_cyber_knight",
    ]
    for mode in ("before", "after", "after_2d"):
        for cid in ids:
            sp = game_dir / "assets" / mode / "sprites" / f"{cid}.png"
            pt = game_dir / "assets" / mode / "portraits" / f"{cid}_portrait_128.png"
            assert sp.exists() and pt.exists()
            with Image.open(sp) as im_s:
                assert im_s.mode == "RGBA" and im_s.size == (512, 512)
            with Image.open(pt) as im_p:
                assert im_p.mode == "RGBA" and im_p.size == (128, 128)

    for zname in (
        "wayang_golek_before_base_unity_godot.zip",
        "wayang_golek_puppet_unity_godot.zip",
        "wayang_golek_2d_rpg_unity_godot.zip",
    ):
        zp = PROJECT_ROOT / "outputs/game_assets" / zname
        assert zp.exists()
        with zipfile.ZipFile(zp, "r") as zf:
            assert zf.testzip() is None
            assert len(zf.namelist()) >= 18


def test_prompt_log_and_recorder_roundtrip(tmp_path: Path) -> None:
    """Verifikasi log prompt nyata dan fungsi append_prompt_entry pada folder terisolasi."""
    entries = load_prompt_entries(PROJECT_ROOT / "prompts/prompt_log.jsonl")
    assert len(entries) >= 5
    assert (PROJECT_ROOT / "prompts/LOG_INTERAKSI_LLM.md").exists()

    tmp_jsonl = tmp_path / "prompt_log.jsonl"
    tmp_md = tmp_path / "LOG_INTERAKSI_LLM.md"
    rec = append_prompt_entry(
        role="peran_4",
        member="Kelompok 6",
        module="tests/test_pipeline.py",
        stage="evaluasi",
        prompt="Uji pencatatan prompt otomatis",
        reason="Pastikan CLI menulis JSONL dan Markdown valid",
        outcome="Roundtrip lulus",
        jsonl_path=tmp_jsonl,
        md_path=tmp_md,
    )
    assert rec["id"] == "PRM-001"
    assert len(load_prompt_entries(tmp_jsonl)) == 1
    assert "PRM-001" in tmp_md.read_text(encoding="utf-8")


def test_final_report_docx_pdf_and_pptx_deliverables() -> None:
    """Verifikasi dokumen laporan Word, PDF, dan slide presentasi PPTX tersedia dan valid."""
    docx_p = PROJECT_ROOT / "docs/Laporan_Tugas_Besar_Kelompok6_Wayang_Golek_LoRA.docx"
    pdf_p = PROJECT_ROOT / "docs/Laporan_Tugas_Besar_Kelompok6_Wayang_Golek_LoRA.pdf"
    pptx_p = PROJECT_ROOT / "docs/Kelompok6_Final_Project_Wayang_Golek_LoRA.pptx"

    for p in (docx_p, pdf_p, pptx_p):
        assert p.exists() and p.stat().st_size > 500_000

    assert pdf_p.read_bytes()[:5] == b"%PDF-"

    with zipfile.ZipFile(docx_p, "r") as zf:
        assert zf.testzip() is None
        assert "word/document.xml" in zf.namelist()
        core_xml = ET.fromstring(zf.read("docProps/core.xml"))
        core_text = " ".join(t.strip() for t in core_xml.itertext() if t.strip())
        assert "Kelompok 6" in core_text
        assert "Irham Muhammad Hamzah" in core_text

    with zipfile.ZipFile(pptx_p, "r") as zf:
        assert zf.testzip() is None
        assert "ppt/presentation.xml" in zf.namelist()
        slides = [n for n in zf.namelist() if n.startswith("ppt/slides/slide") and n.endswith(".xml")]
        assert len(slides) == 12
