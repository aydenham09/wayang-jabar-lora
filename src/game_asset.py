"""Konversi aset game RGBA, alignment kaki 512x512, HUD 128x128, uji siluet, CLIP roster, mockup & ZIP."""

from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps
from scipy import ndimage

DEFAULT_CANVAS_SIZE = 512
DEFAULT_FOOT_MARGIN_PX = 16
DEFAULT_PORTRAIT_SIZE = 128
NEUTRAL_CLIP_BG = (245, 243, 238)

_REMBG_SESSIONS: dict[str, Any] = {}


def create_rembg_session(model_name: str = "u2net") -> Any:
    """Buat atau gunakan ulang sesi ONNX rembg agar model tidak dimuat berkali-kali."""
    if model_name not in _REMBG_SESSIONS:
        from rembg import new_session

        _REMBG_SESSIONS[model_name] = new_session(model_name)
    return _REMBG_SESSIONS[model_name]


def _cleanup_alpha_mask(
    rgba: Image.Image,
    hard_alpha_cutoff: int = 18,
    clean_small_islands: bool = True,
    min_island_ratio: float = 0.015,
) -> Image.Image:
    """Bersihkan residu halo transparan dan serpihan pulau kecil di sekitar kain batik."""
    arr = np.array(rgba.convert("RGBA"), dtype=np.uint8)
    alpha = arr[:, :, 3]
    alpha = np.where(alpha < hard_alpha_cutoff, 0, alpha).astype(np.uint8)

    if clean_small_islands:
        binary = alpha >= hard_alpha_cutoff
        labeled, num_features = ndimage.label(binary, structure=np.ones((3, 3), dtype=np.int8))
        if num_features > 1:
            sizes = np.bincount(labeled.ravel())
            sizes[0] = 0
            largest = int(sizes.max())
            if largest > 0:
                min_px = max(25, int(largest * min_island_ratio))
                keep = np.zeros(num_features + 1, dtype=bool)
                keep[1:] = sizes[1:] >= min_px
                # Pastikan komponen terbesar selalu dipertahankan.
                keep[int(sizes.argmax())] = True
                alpha = np.where(keep[labeled], alpha, 0).astype(np.uint8)

    arr[:, :, 3] = alpha
    # Nolkan RGB piksel transparan untuk mencegah halo saat bilinear filtering di Unity/Godot.
    arr[alpha == 0, :3] = 0
    return Image.fromarray(arr, mode="RGBA")


def remove_background_rgba(
    image: Image.Image,
    *,
    session: Any | None = None,
    model_name: str = "u2net",
    alpha_matting: bool = True,
    foreground_threshold: int = 240,
    background_threshold: int = 12,
    erode_size: int = 6,
    hard_alpha_cutoff: int = 18,
    clean_small_islands: bool = True,
    min_island_ratio: float = 0.015,
) -> Image.Image:
    """Hapus latar belakang menjadi PNG RGBA transparan dengan potongan tepi batik rapi."""
    from rembg import remove

    active_session = session if session is not None else create_rembg_session(model_name)
    src = image.convert("RGB")

    if alpha_matting:
        try:
            cutout = remove(
                src,
                session=active_session,
                alpha_matting=True,
                alpha_matting_foreground_threshold=int(foreground_threshold),
                alpha_matting_background_threshold=int(background_threshold),
                alpha_matting_erode_size=int(erode_size),
            )
        except ValueError:
            # Pymatting melempar ValueError saat trimap terlalu ekstrem pada gambar dengan bingkai penuh.
            cutout = remove(src, session=active_session, alpha_matting=False)
    else:
        cutout = remove(src, session=active_session, alpha_matting=False)

    if not isinstance(cutout, Image.Image):
        cutout = Image.fromarray(np.asarray(cutout)).convert("RGBA")

    return _cleanup_alpha_mask(
        cutout,
        hard_alpha_cutoff=hard_alpha_cutoff,
        clean_small_islands=clean_small_islands,
        min_island_ratio=min_island_ratio,
    )


def _find_alpha_bbox(rgba: Image.Image, alpha_threshold: int = 20) -> tuple[int, int, int, int] | None:
    alpha = np.asarray(rgba.convert("RGBA"))[:, :, 3]
    ys, xs = np.where(alpha >= alpha_threshold)
    if ys.size == 0 or xs.size == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def normalize_sprite_canvas(
    rgba_image: Image.Image,
    *,
    canvas_size: int = DEFAULT_CANVAS_SIZE,
    foot_margin_px: int = DEFAULT_FOOT_MARGIN_PX,
    top_margin_px: int = 16,
    side_margin_px: int = 20,
    alpha_threshold: int = 20,
) -> tuple[Image.Image, dict[str, Any]]:
    """Skalakan proporsional dan ratakan posisi kaki karakter ke garis dasar yang seragam pada kanvas 512x512."""
    rgba = rgba_image.convert("RGBA")
    bbox = _find_alpha_bbox(rgba, alpha_threshold=alpha_threshold)
    canvas = Image.new("RGBA", (canvas_size, canvas_size), (0, 0, 0, 0))

    target_foot_y = canvas_size - foot_margin_px - 1
    if bbox is None:
        return canvas, {
            "canvas_size": canvas_size,
            "foot_margin_px": foot_margin_px,
            "target_foot_y": target_foot_y,
            "actual_foot_y": None,
            "foot_deviation_px": canvas_size,
            "bbox": None,
            "sprite_width": 0,
            "sprite_height": 0,
            "scale_factor": 0.0,
            "height_occupancy_pct": 0.0,
            "pivot_normalized": [0.5, round(foot_margin_px / canvas_size, 5)],
        }

    x0, y0, x1, y1 = bbox
    cropped = rgba.crop((x0, y0, x1, y1))
    crop_w, crop_h = cropped.size

    max_w = max(1, canvas_size - 2 * side_margin_px)
    max_h = max(1, canvas_size - top_margin_px - foot_margin_px)
    scale = min(max_w / crop_w, max_h / crop_h)
    new_w = max(1, int(round(crop_w * scale)))
    new_h = max(1, int(round(crop_h * scale)))

    resized = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)
    paste_x = (canvas_size - new_w) // 2
    paste_y = canvas_size - foot_margin_px - new_h
    canvas.paste(resized, (paste_x, paste_y), resized)

    final_bbox = _find_alpha_bbox(canvas, alpha_threshold=alpha_threshold)
    if final_bbox is not None:
        fx0, fy0, fx1, fy1 = final_bbox
        actual_foot_y = fy1 - 1
        foot_dev = abs(actual_foot_y - target_foot_y)
        final_w = fx1 - fx0
        final_h = fy1 - fy0
    else:
        actual_foot_y = None
        foot_dev = canvas_size
        final_w = 0
        final_h = 0

    placement = {
        "canvas_size": canvas_size,
        "foot_margin_px": foot_margin_px,
        "target_foot_y": target_foot_y,
        "actual_foot_y": actual_foot_y,
        "foot_deviation_px": int(foot_dev),
        "bbox": list(final_bbox) if final_bbox is not None else None,
        "sprite_width": int(final_w),
        "sprite_height": int(final_h),
        "scale_factor": round(float(scale), 4),
        "height_occupancy_pct": round(100.0 * final_h / canvas_size, 2),
        "pivot_normalized": [0.5, round(foot_margin_px / canvas_size, 5)],
    }
    return canvas, placement


def create_hud_portrait(
    rgba_sprite: Image.Image,
    *,
    size: int = DEFAULT_PORTRAIT_SIZE,
    upper_body_ratio: float = 0.44,
    headroom_ratio: float = 0.08,
    alpha_threshold: int = 20,
) -> Image.Image:
    """Buat ikon potret HUD 128x128 RGBA berfokus pada wajah, mahkota/siger, dan bahu karakter."""
    rgba = rgba_sprite.convert("RGBA")
    bbox = _find_alpha_bbox(rgba, alpha_threshold=alpha_threshold)
    if bbox is None:
        return Image.new("RGBA", (size, size), (0, 0, 0, 0))

    x0, y0, x1, y1 = bbox
    sprite_h = y1 - y0
    upper_bottom = min(y1, y0 + max(16, int(round(sprite_h * upper_body_ratio))))
    head_bottom = min(y1, y0 + max(16, int(round(sprite_h * 0.28))))

    alpha = np.asarray(rgba)[:, :, 3]
    # Fokuskan titik tengah horizontal pada area kepala/mahkota agar senjata atau jubah lebar tidak menggeser potret.
    head_mask = alpha[y0:head_bottom, x0:x1] >= alpha_threshold
    _, hx = np.where(head_mask)
    if hx.size > 0:
        cx = x0 + float(np.median(hx))
        head_w = int(np.percentile(hx, 92) - np.percentile(hx, 8)) + 1
    else:
        cx = 0.5 * (x0 + x1)
        head_w = x1 - x0

    upper_h = upper_bottom - y0
    headroom = int(round(upper_h * headroom_ratio))
    # Gunakan tinggi badan atas sebagai acuan utama agar proporsi close-up HUD konsisten meski pose tangan melebar.
    side = int(round(max(upper_h + headroom * 2, min(head_w * 1.35, upper_h * 1.35))))
    side = max(48, min(side, max(rgba.size)))

    crop_x0 = int(round(cx - side / 2.0))
    crop_y0 = int(round(y0 - headroom))
    crop_x1 = crop_x0 + side
    crop_y1 = crop_y0 + side

    # Gunakan kanvas ber-padding transparan jika crop melewati tepi atas/samping sprite.
    square = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    src_x0 = max(0, crop_x0)
    src_y0 = max(0, crop_y0)
    src_x1 = min(rgba.width, crop_x1)
    src_y1 = min(rgba.height, crop_y1)

    if src_x1 > src_x0 and src_y1 > src_y0:
        region = rgba.crop((src_x0, src_y0, src_x1, src_y1))
        square.paste(region, (src_x0 - crop_x0, src_y0 - crop_y0), region)

    return square.resize((size, size), Image.Resampling.LANCZOS)


def generate_silhouette(
    rgba_sprite: Image.Image,
    *,
    fg_color: tuple[int, int, int, int] = (20, 24, 32, 255),
    bg_color: tuple[int, int, int, int] = (244, 240, 232, 255),
    alpha_threshold: int = 25,
) -> Image.Image:
    """Render citra siluet solid untuk pengujian keterbacaan bentuk (silhouette test)."""
    rgba = rgba_sprite.convert("RGBA")
    alpha = np.asarray(rgba)[:, :, 3]
    mask = alpha >= alpha_threshold

    out = np.empty((rgba.height, rgba.width, 4), dtype=np.uint8)
    out[:, :] = bg_color
    out[mask] = fg_color
    return Image.fromarray(out, mode="RGBA")


def evaluate_silhouette(
    rgba_sprite: Image.Image,
    *,
    alpha_threshold: int = 25,
    target_foot_y: int = DEFAULT_CANVAS_SIZE - DEFAULT_FOOT_MARGIN_PX - 1,
) -> dict[str, Any]:
    """Hitung metrik keterbacaan siluet, kebersihan alpha, dan alignment kaki sprite game."""
    rgba = rgba_sprite.convert("RGBA")
    alpha = np.asarray(rgba)[:, :, 3]
    h, w = alpha.shape
    total_px = h * w

    fg_mask = alpha >= alpha_threshold
    fg_px = int(fg_mask.sum())
    transparent_px = int((alpha == 0).sum())
    fg_coverage_pct = 100.0 * fg_px / total_px
    transparent_bg_pct = 100.0 * transparent_px / total_px

    ys, xs = np.where(fg_mask)
    if fg_px == 0:
        return {
            "foreground_coverage_pct": 0.0,
            "transparent_bg_pct": 100.0,
            "bbox_fill_ratio": 0.0,
            "connected_components": 0,
            "main_component_ratio": 0.0,
            "border_touch_ratio": 0.0,
            "contour_distinctiveness": 0.0,
            "foot_y": None,
            "foot_deviation_px": h,
            "silhouette_pass": False,
            "readiness_score": 0.0,
        }

    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    bbox_area = max(1, (x1 - x0) * (y1 - y0))
    bbox_fill_ratio = fg_px / bbox_area

    labeled, num_comp = ndimage.label(fg_mask, structure=np.ones((3, 3), dtype=np.int8))
    comp_sizes = np.bincount(labeled.ravel())[1:]
    main_comp_ratio = float(comp_sizes.max() / fg_px) if comp_sizes.size > 0 else 0.0

    # Deteksi kebocoran tepi atau bingkai foto yang gagal terpotong.
    border_mask = np.concatenate([fg_mask[0, :], fg_mask[-1, :], fg_mask[:, 0], fg_mask[:, -1]])
    border_touch_ratio = float(border_mask.mean())

    eroded = ndimage.binary_erosion(fg_mask)
    perimeter_px = int((fg_mask ^ eroded).sum())
    contour_distinctiveness = float(perimeter_px / math.sqrt(max(fg_px, 1)))

    actual_foot_y = y1 - 1
    foot_dev = abs(actual_foot_y - target_foot_y)

    checks = {
        "has_transparency": transparent_bg_pct >= 20.0,
        "coverage_ok": 10.0 <= fg_coverage_pct <= 72.0,
        "not_solid_block": bbox_fill_ratio <= 0.86,
        "coherent_body": main_comp_ratio >= 0.88,
        "clean_border": border_touch_ratio <= 0.04,
        "foot_aligned": foot_dev <= 3,
    }
    silhouette_pass = all(checks.values())

    # Skor kesiapan game 0-100 berdasarkan kebersihan cutout, siluet, dan alignment kaki.
    score_trans = min(1.0, transparent_bg_pct / 35.0) * 20.0
    score_cov = (1.0 if 14.0 <= fg_coverage_pct <= 62.0 else max(0.0, 1.0 - abs(fg_coverage_pct - 38.0) / 50.0)) * 20.0
    score_shape = (1.0 if 0.25 <= bbox_fill_ratio <= 0.78 else max(0.0, 1.0 - max(0.0, bbox_fill_ratio - 0.78) * 4.0)) * 15.0
    score_comp = min(1.0, main_comp_ratio) * 15.0
    score_border = max(0.0, 1.0 - border_touch_ratio * 8.0) * 15.0
    score_foot = max(0.0, 1.0 - foot_dev / 16.0) * 15.0
    readiness_score = round(score_trans + score_cov + score_shape + score_comp + score_border + score_foot, 2)

    return {
        "foreground_coverage_pct": round(fg_coverage_pct, 2),
        "transparent_bg_pct": round(transparent_bg_pct, 2),
        "bbox_fill_ratio": round(float(bbox_fill_ratio), 4),
        "connected_components": int(num_comp),
        "main_component_ratio": round(main_comp_ratio, 4),
        "border_touch_ratio": round(border_touch_ratio, 4),
        "contour_distinctiveness": round(contour_distinctiveness, 3),
        "foot_y": int(actual_foot_y),
        "foot_deviation_px": int(foot_dev),
        "checks": checks,
        "silhouette_pass": bool(silhouette_pass),
        "readiness_score": readiness_score,
    }


def composite_on_neutral_bg(rgba_image: Image.Image, bg_rgb: tuple[int, int, int] = NEUTRAL_CLIP_BG) -> Image.Image:
    """Komposit sprite RGBA di atas latar studio netral sebelum dievaluasi CLIP."""
    rgba = rgba_image.convert("RGBA")
    bg = Image.new("RGBA", rgba.size, (*bg_rgb, 255))
    return Image.alpha_composite(bg, rgba).convert("RGB")


def process_single_character_asset(
    source_image: Image.Image,
    *,
    session: Any | None = None,
    model_name: str = "u2net",
    alpha_matting: bool = True,
    canvas_size: int = DEFAULT_CANVAS_SIZE,
    foot_margin_px: int = DEFAULT_FOOT_MARGIN_PX,
    portrait_size: int = DEFAULT_PORTRAIT_SIZE,
) -> dict[str, Any]:
    """Konversi satu gambar mentah menjadi sprite 512x512 RGBA, HUD 128x128, dan siluet."""
    cutout = remove_background_rgba(
        source_image,
        session=session,
        model_name=model_name,
        alpha_matting=alpha_matting,
    )
    sprite, placement = normalize_sprite_canvas(
        cutout,
        canvas_size=canvas_size,
        foot_margin_px=foot_margin_px,
    )
    portrait = create_hud_portrait(sprite, size=portrait_size)
    silhouette = generate_silhouette(sprite)
    sil_metrics = evaluate_silhouette(
        sprite,
        target_foot_y=canvas_size - foot_margin_px - 1,
    )
    return {
        "sprite_rgba": sprite,
        "portrait_128": portrait,
        "silhouette": silhouette,
        "placement": placement,
        "silhouette_metrics": sil_metrics,
    }


def _rel_posix(path: Path, project_root: Path | None) -> str:
    if project_root is None:
        return path.as_posix()
    try:
        return path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def convert_roster_to_game_assets(
    character_entries: list[dict[str, Any]],
    output_dir: Path,
    *,
    mode_name: str,
    preset_label: str,
    lora_scale: float,
    project_root: Path | None = None,
    session: Any | None = None,
    model_name: str = "u2net",
    alpha_matting: bool = True,
    canvas_size: int = DEFAULT_CANVAS_SIZE,
    foot_margin_px: int = DEFAULT_FOOT_MARGIN_PX,
    portrait_size: int = DEFAULT_PORTRAIT_SIZE,
) -> dict[str, Any]:
    """Konversi seluruh roster 6 karakter menjadi direktori aset game siap pakai + manifest.json."""
    active_session = session if session is not None else create_rembg_session(model_name)
    sprites_dir = output_dir / "sprites"
    portraits_dir = output_dir / "portraits"
    silhouettes_dir = output_dir / "silhouettes"
    for d in (sprites_dir, portraits_dir, silhouettes_dir):
        d.mkdir(parents=True, exist_ok=True)

    characters_meta: list[dict[str, Any]] = []
    for entry in character_entries:
        char_id = str(entry["id"])
        src_path = Path(entry["source_image_path"])
        if project_root is not None and not src_path.is_absolute():
            src_path = project_root / src_path
        if not src_path.exists():
            raise FileNotFoundError(f"Gambar sumber karakter '{char_id}' tidak ditemukan: {src_path}")

        src_img = Image.open(src_path).convert("RGB")
        res = process_single_character_asset(
            src_img,
            session=active_session,
            model_name=model_name,
            alpha_matting=alpha_matting,
            canvas_size=canvas_size,
            foot_margin_px=foot_margin_px,
            portrait_size=portrait_size,
        )

        sprite_path = sprites_dir / f"{char_id}.png"
        portrait_path = portraits_dir / f"{char_id}_portrait_128.png"
        silhouette_path = silhouettes_dir / f"{char_id}_silhouette.png"

        res["sprite_rgba"].save(sprite_path, format="PNG")
        res["portrait_128"].save(portrait_path, format="PNG")
        res["silhouette"].save(silhouette_path, format="PNG")

        characters_meta.append(
            {
                "id": char_id,
                "name": entry.get("name", char_id),
                "short_name": entry.get("short_name", char_id),
                "role": entry.get("role", "RPG Character"),
                "faction": entry.get("faction", "hero"),
                "stats": {
                    "hp": int(entry.get("hp", 100)),
                    "mp": int(entry.get("mp", 80)),
                    "atk": int(entry.get("atk", 80)),
                    "defense": int(entry.get("defense", 70)),
                    "skill": entry.get("skill", "Jurus Wayang"),
                },
                "seed": int(entry.get("seed", 42)),
                "eval_text": entry.get("eval_text", ""),
                "source_image_path": _rel_posix(src_path, project_root),
                "sprite_path": _rel_posix(sprite_path, project_root),
                "portrait_path": _rel_posix(portrait_path, project_root),
                "silhouette_path": _rel_posix(silhouette_path, project_root),
                "sprite_size": [canvas_size, canvas_size],
                "portrait_size": [portrait_size, portrait_size],
                "sprite_mode": "RGBA",
                "placement": res["placement"],
                "silhouette_metrics": res["silhouette_metrics"],
            }
        )

    pass_count = sum(1 for c in characters_meta if c["silhouette_metrics"]["silhouette_pass"])
    avg_readiness = sum(c["silhouette_metrics"]["readiness_score"] for c in characters_meta) / max(1, len(characters_meta))
    max_foot_dev = max((c["placement"]["foot_deviation_px"] for c in characters_meta), default=0)
    avg_coverage = sum(c["silhouette_metrics"]["foreground_coverage_pct"] for c in characters_meta) / max(1, len(characters_meta))
    avg_border_touch = sum(c["silhouette_metrics"]["border_touch_ratio"] for c in characters_meta) / max(1, len(characters_meta))

    manifest = {
        "mode": mode_name,
        "preset_label": preset_label,
        "lora_scale": float(lora_scale),
        "rembg_model": model_name,
        "canvas_size": canvas_size,
        "foot_margin_px": foot_margin_px,
        "foot_baseline_y": canvas_size - foot_margin_px - 1,
        "pivot_normalized": [0.5, round(foot_margin_px / canvas_size, 5)],
        "portrait_size": portrait_size,
        "character_count": len(characters_meta),
        "summary": {
            "silhouette_pass_count": pass_count,
            "silhouette_pass_rate_pct": round(100.0 * pass_count / max(1, len(characters_meta)), 1),
            "avg_readiness_score": round(avg_readiness, 2),
            "max_foot_deviation_px": int(max_foot_dev),
            "avg_foreground_coverage_pct": round(avg_coverage, 2),
            "avg_border_touch_ratio": round(avg_border_touch, 4),
        },
        "characters": characters_meta,
    }

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def evaluate_roster_clip_consistency(
    manifest: dict[str, Any],
    *,
    project_root: Path,
    evaluator: Any | None = None,
    reference_centroid: Any | None = None,
    reference_dir: Path | None = None,
    use_rgba_sprite: bool = True,
) -> dict[str, Any]:
    """Hitung konsistensi gaya satu roster (pairwise cosine CLIP), Style Similarity, dan Text Alignment."""
    import torch
    from src.evaluator import ClipEvaluator

    own_evaluator = evaluator is None
    clip_eval = evaluator if evaluator is not None else ClipEvaluator()

    if reference_centroid is None:
        ref_dir = reference_dir if reference_dir is not None else (project_root / "data/processed")
        ref_paths = sorted(ref_dir.glob("*.png"))
        if not ref_paths:
            raise FileNotFoundError(f"Tidak ada gambar referensi Wayang Golek di: {ref_dir}")
        reference_centroid = clip_eval.build_reference_centroid(ref_paths)

    characters = manifest["characters"]
    feats = []
    per_char_records: list[dict[str, Any]] = []

    for char in characters:
        rel_path = char["sprite_path"] if use_rgba_sprite else char["source_image_path"]
        img_path = Path(rel_path)
        if not img_path.is_absolute():
            img_path = project_root / img_path
        img = Image.open(img_path)
        rgb = composite_on_neutral_bg(img) if img.mode == "RGBA" else img.convert("RGB")

        img_feat = clip_eval.encode_image(rgb)
        feats.append(img_feat)

        style_sim = float((img_feat @ reference_centroid.T).item() * 100.0)
        eval_text = char.get("eval_text", "")
        text_score = float((img_feat @ clip_eval.encode_text(eval_text).T).item() * 100.0) if eval_text else 0.0

        per_char_records.append(
            {
                "id": char["id"],
                "name": char.get("name", char["id"]),
                "wayang_style_similarity": round(style_sim, 2),
                "clip_text_score": round(text_score, 2),
            }
        )

    mat_tensor = torch.cat(feats, dim=0)
    sim_matrix = (mat_tensor @ mat_tensor.T).detach().cpu().numpy() * 100.0
    n = sim_matrix.shape[0]

    roster_centroid = mat_tensor.mean(dim=0, keepdim=True)
    roster_centroid = roster_centroid / roster_centroid.norm(dim=-1, keepdim=True)
    centroid_sims = ((mat_tensor @ roster_centroid.T).squeeze(-1).detach().cpu().numpy() * 100.0).tolist()

    off_diag_vals: list[float] = []
    for i in range(n):
        peer_vals = [float(sim_matrix[i, j]) for j in range(n) if j != i]
        off_diag_vals.extend(peer_vals)
        per_char_records[i]["mean_peer_similarity"] = round(float(np.mean(peer_vals)) if peer_vals else 100.0, 2)
        per_char_records[i]["centroid_similarity"] = round(float(centroid_sims[i]), 2)

    if own_evaluator:
        del clip_eval
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {
        "mode": manifest["mode"],
        "preset_label": manifest["preset_label"],
        "evaluated_on": "rgba_sprite_neutral_bg" if use_rgba_sprite else "raw_rgb",
        "character_ids": [c["id"] for c in characters],
        "roster_style_consistency_mean": round(float(np.mean(off_diag_vals)) if off_diag_vals else 100.0, 2),
        "roster_style_consistency_std": round(float(np.std(off_diag_vals)) if off_diag_vals else 0.0, 2),
        "roster_style_consistency_min": round(float(np.min(off_diag_vals)) if off_diag_vals else 100.0, 2),
        "roster_style_consistency_max": round(float(np.max(off_diag_vals)) if off_diag_vals else 100.0, 2),
        "roster_centroid_cohesion_mean": round(float(np.mean(centroid_sims)), 2),
        "avg_wayang_style_similarity": round(float(np.mean([r["wayang_style_similarity"] for r in per_char_records])), 2),
        "avg_clip_text_score": round(float(np.mean([r["clip_text_score"] for r in per_char_records])), 2),
        "pairwise_matrix": [[round(float(v), 2) for v in row] for row in sim_matrix],
        "per_character": per_char_records,
    }


def _build_engine_import_guide(manifest: dict[str, Any], pack_name: str) -> str:
    canvas = manifest["canvas_size"]
    foot_margin = manifest["foot_margin_px"]
    pivot_y = manifest["pivot_normalized"][1]
    godot_offset_y = -int((canvas / 2) - foot_margin)

    return f"""# Panduan Impor Aset Game Unity & Godot — {pack_name}

Paket ini berisi 6 sprite karakter RPG Wayang Golek Jawa Barat (`{manifest['preset_label']}`, LoRA scale `{manifest['lora_scale']:.2f}`).

## Struktur Paket
- `sprites/*.png` — Sprite full-body `{canvas}x{canvas}` PNG RGBA transparan, posisi kaki rata di garis dasar `y = {manifest['foot_baseline_y']}` (margin bawah `{foot_margin} px`).
- `portraits/*_portrait_128.png` — Ikon potret HUD `{manifest['portrait_size']}x{manifest['portrait_size']}` PNG RGBA berfokus pada wajah dan mahkota (`makuta`/`siger`).
- `silhouettes/*_silhouette.png` — Siluet uji keterbacaan karakter.
- `manifest.json` — Metadata karakter, statistik RPG, pivot, dan metrik kelayakan game.

## Pengaturan Impor Unity (2D URP / Built-in)
1. Ekstrak folder ini ke `Assets/Art/WayangGolek/{pack_name}/`.
2. Pilih seluruh file di `sprites/` lalu atur di Inspector:
   - **Texture Type**: `Sprite (2D and UI)`
   - **Sprite Mode**: `Single`
   - **Pixels Per Unit**: `100`
   - **Pivot**: `Custom` -> `X = 0.5`, `Y = {pivot_y}` (tepat pada garis tapak kaki)
   - **Alpha Is Transparency**: `Enabled`
   - **Filter Mode**: `Bilinear` (atau `Trilinear` untuk kamera zoom)
   - **Compression**: `High Quality` (atau `None` untuk kualitas batik maksimal)
3. Pilih seluruh file di `portraits/` -> **Texture Type**: `Sprite (2D and UI)`, **Pivot**: `Center (0.5, 0.5)`.

## Pengaturan Impor Godot 4.x
1. Ekstrak folder ini ke `res://assets/wayang_golek/{pack_name}/`.
2. Pada tab **Import** untuk `sprites/*.png`:
   - **Import As**: `Texture2D`
   - **Compress / Mode**: `Lossless` (menjaga detail ornamen emas dan kain batik)
   - **Mipmaps / Generate**: `Enabled`
3. Pada node `Sprite2D` karakter:
   - **Centered**: `On`
   - **Offset**: `Vector2(0, {godot_offset_y})` agar titik posisi node berada tepat di pijakan kaki karakter.
4. Pada node UI `TextureRect` untuk HUD potret `128x128`:
   - **Stretch Mode**: `Keep Aspect Centered`.
"""


def package_game_assets_zip(
    assets_dir: Path,
    output_zip_path: Path,
    *,
    pack_name: str,
    manifest: dict[str, Any] | None = None,
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Bungkus sprites RGBA 512x512, HUD 128x128, siluet, manifest, dan panduan Unity/Godot menjadi .zip."""
    manifest_file = assets_dir / "manifest.json"
    if manifest is None:
        if not manifest_file.exists():
            raise FileNotFoundError(f"manifest.json tidak ditemukan di {assets_dir}")
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))

    output_zip_path.parent.mkdir(parents=True, exist_ok=True)
    added_entries: list[str] = []

    with zipfile.ZipFile(output_zip_path, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for subfolder in ("sprites", "portraits", "silhouettes"):
            sub_dir = assets_dir / subfolder
            if not sub_dir.exists():
                continue
            for file_path in sorted(sub_dir.glob("*.png")):
                arcname = f"{pack_name}/{subfolder}/{file_path.name}"
                zf.write(file_path, arcname=arcname)
                added_entries.append(arcname)

        manifest_arc = f"{pack_name}/manifest.json"
        zf.writestr(manifest_arc, json.dumps(manifest, indent=2, ensure_ascii=False))
        added_entries.append(manifest_arc)

        guide_arc = f"{pack_name}/UNITY_GODOT_IMPORT_GUIDE.md"
        zf.writestr(guide_arc, _build_engine_import_guide(manifest, pack_name))
        added_entries.append(guide_arc)

    with zipfile.ZipFile(output_zip_path, mode="r") as zf:
        bad_member = zf.testzip()

    size_kb = round(output_zip_path.stat().st_size / 1024.0, 2)
    return {
        "pack_name": pack_name,
        "zip_path": _rel_posix(output_zip_path, project_root),
        "size_kb": size_kb,
        "file_count": len(added_entries),
        "integrity_ok": bad_member is None,
        "entries": added_entries,
    }


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Muat font sistem Windows/Linux yang bersih untuk mockup UI, dengan fallback bawaan PIL."""
    candidates = (
        [
            "C:/Windows/Fonts/segoeuib.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _resolve_asset_image(rel_or_abs: str, project_root: Path) -> Image.Image:
    p = Path(rel_or_abs)
    if not p.is_absolute():
        p = project_root / p
    return Image.open(p).convert("RGBA")


def _draw_rounded_box(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    radius: int,
    fill: tuple[int, int, int, int],
    outline: tuple[int, int, int, int] | None = None,
    width: int = 2,
) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def _draw_bar(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    w: int,
    h: int,
    ratio: float,
    fill_color: tuple[int, int, int, int],
    bg_color: tuple[int, int, int, int] = (28, 22, 18, 235),
) -> None:
    ratio = max(0.0, min(1.0, ratio))
    draw.rounded_rectangle((x, y, x + w, y + h), radius=h // 2, fill=bg_color, outline=(120, 96, 56, 200), width=1)
    fill_w = max(h, int(round(w * ratio))) if ratio > 0 else 0
    if fill_w > 0:
        draw.rounded_rectangle((x, y, x + fill_w, y + h), radius=h // 2, fill=fill_color)


def _draw_portrait_badge(
    canvas: Image.Image,
    portrait: Image.Image,
    x: int,
    y: int,
    size: int,
    border_color: tuple[int, int, int, int],
    bg_color: tuple[int, int, int, int] = (42, 32, 24, 255),
) -> None:
    draw = ImageDraw.Draw(canvas, "RGBA")
    _draw_rounded_box(draw, (x, y, x + size, y + size), radius=10, fill=bg_color, outline=border_color, width=3)
    inner = size - 8
    resized = portrait.resize((inner, inner), Image.Resampling.LANCZOS)
    canvas.alpha_composite(resized, (x + 4, y + 4))


def render_character_select_mockup(
    before_manifest: dict[str, Any],
    after_manifest: dict[str, Any],
    before_clip: dict[str, Any],
    after_clip: dict[str, Any],
    project_root: Path,
    output_path: Path,
    *,
    after_2d_manifest: dict[str, Any] | None = None,
    after_2d_clip: dict[str, Any] | None = None,
) -> Path:
    """Render mockup layar Character Select RPG membandingkan Before vs After (dan opsional 2D Stylized RPG)."""
    rows: list[tuple[str, str, dict[str, Any], dict[str, Any], tuple[int, int, int, int]]] = [
        (
            "BEFORE — Base SD v1.5 (Tanpa LoRA)",
            (
                f"CLIP Roster Consistency: {before_clip['roster_style_consistency_mean']:.1f}  |  "
                f"Wayang Style: {before_clip['avg_wayang_style_similarity']:.1f}  |  "
                f"Silhouette Pass: {before_manifest['summary']['silhouette_pass_count']}/6"
            ),
            before_manifest,
            before_clip,
            (156, 163, 175, 255),
        ),
        (
            "AFTER — Puppet Wayang LoRA (scale=0.85)",
            (
                f"CLIP Roster Consistency: {after_clip['roster_style_consistency_mean']:.1f} "
                f"({after_clip['roster_style_consistency_mean'] - before_clip['roster_style_consistency_mean']:+.1f})  |  "
                f"Wayang Style: {after_clip['avg_wayang_style_similarity']:.1f} "
                f"({after_clip['avg_wayang_style_similarity'] - before_clip['avg_wayang_style_similarity']:+.1f})  |  "
                f"Silhouette Pass: {after_manifest['summary']['silhouette_pass_count']}/6"
            ),
            after_manifest,
            after_clip,
            (212, 168, 67, 255),
        ),
    ]
    if after_2d_manifest is not None and after_2d_clip is not None:
        rows.append(
            (
                "AFTER — 2D Stylized RPG Preset (scale=0.60)",
                (
                    f"CLIP Roster Consistency: {after_2d_clip['roster_style_consistency_mean']:.1f} "
                    f"({after_2d_clip['roster_style_consistency_mean'] - before_clip['roster_style_consistency_mean']:+.1f})  |  "
                    f"Wayang Style: {after_2d_clip['avg_wayang_style_similarity']:.1f} "
                    f"({after_2d_clip['avg_wayang_style_similarity'] - before_clip['avg_wayang_style_similarity']:+.1f})  |  "
                    f"Silhouette Pass: {after_2d_manifest['summary']['silhouette_pass_count']}/6"
                ),
                after_2d_manifest,
                after_2d_clip,
                (72, 180, 166, 255),
            )
        )

    w = 1560
    header_h = 104
    row_h = 370
    pad_x = 36
    gap_y = 22
    footer_h = 44
    h = header_h + len(rows) * row_h + (len(rows) - 1) * gap_y + footer_h + 24

    canvas = Image.new("RGBA", (w, h), (22, 17, 13, 255))
    draw = ImageDraw.Draw(canvas, "RGBA")

    # Header palet kayu jati dan emas wayang.
    draw.rectangle((0, 0, w, header_h), fill=(31, 23, 17, 255))
    draw.line((0, header_h - 2, w, header_h - 2), fill=(212, 168, 67, 210), width=3)

    f_title = _load_font(28, bold=True)
    f_sub = _load_font(15, bold=False)
    f_row_title = _load_font(19, bold=True)
    f_row_metric = _load_font(14, bold=False)
    f_card_name = _load_font(15, bold=True)
    f_card_role = _load_font(12, bold=False)
    f_small = _load_font(12, bold=True)

    draw.text((pad_x, 20), "WAYANG GOLEK RPG — CHARACTER SELECT MOCKUP (BEFORE vs AFTER)", fill=(246, 236, 218, 255), font=f_title)
    draw.text(
        (pad_x, 60),
        "Seluruh sprite diekspor 512x512 RGBA transparan (rembg) dengan garis tapak kaki seragam + ikon potret HUD 128x128",
        fill=(206, 190, 166, 255),
        font=f_sub,
    )

    n_cards = 6
    card_gap = 16
    card_w = (w - 2 * pad_x - (n_cards - 1) * card_gap) // n_cards

    for r_idx, (row_title, row_metrics, manifest, clip_data, accent) in enumerate(rows):
        ry = header_h + 18 + r_idx * (row_h + gap_y)
        _draw_rounded_box(
            draw,
            (pad_x - 10, ry, w - pad_x + 10, ry + row_h),
            radius=14,
            fill=(34, 26, 20, 255),
            outline=(accent[0], accent[1], accent[2], 145),
            width=2,
        )
        draw.text((pad_x + 6, ry + 12), row_title, fill=accent, font=f_row_title)
        draw.text((pad_x + 6, ry + 39), row_metrics, fill=(228, 218, 202, 255), font=f_row_metric)

        clip_by_id = {c["id"]: c for c in clip_data["per_character"]}
        card_top = ry + 68
        card_h = row_h - 82

        for c_idx, char in enumerate(manifest["characters"][:n_cards]):
            cx = pad_x + c_idx * (card_w + card_gap)
            is_boss = char.get("faction") == "boss"
            card_border = (196, 62, 54, 230) if is_boss else (accent[0], accent[1], accent[2], 160)
            _draw_rounded_box(
                draw,
                (cx, card_top, cx + card_w, card_top + card_h),
                radius=10,
                fill=(46, 36, 28, 255),
                outline=card_border,
                width=2,
            )

            # Area panggung kecil di dalam kartu dengan garis lantai seragam.
            stage_box = (cx + 10, card_top + 10, cx + card_w - 10, card_top + 206)
            _draw_rounded_box(
                draw,
                stage_box,
                radius=8,
                fill=(242, 236, 224, 255),
                outline=(120, 102, 78, 120),
                width=1,
            )

            sprite = _resolve_asset_image(char["sprite_path"], project_root)
            stage_w = stage_box[2] - stage_box[0]
            stage_h = stage_box[3] - stage_box[1]
            spr_side = min(stage_w - 8, stage_h - 8)
            spr_resized = sprite.resize((spr_side, spr_side), Image.Resampling.LANCZOS)
            sx = stage_box[0] + (stage_w - spr_side) // 2
            sy = stage_box[1] + (stage_h - spr_side) // 2

            # Garis tipis referensi tapak kaki (y = 496/512) pada setiap kartu.
            foot_y_px = sy + int(round(spr_side * (manifest["foot_baseline_y"] / manifest["canvas_size"])))
            draw.line((stage_box[0] + 10, foot_y_px, stage_box[2] - 10, foot_y_px), fill=(180, 140, 80, 110), width=1)
            canvas.alpha_composite(spr_resized, (sx, sy))

            # Mini HUD portrait 128x128 di sudut kanan atas kartu.
            portrait = _resolve_asset_image(char["portrait_path"], project_root)
            _draw_portrait_badge(canvas, portrait, cx + card_w - 60, card_top + 14, 48, border_color=card_border)

            # Nama karakter, peran, dan skor CLIP.
            draw.text((cx + 12, card_top + 214), char["name"], fill=(248, 241, 228, 255), font=f_card_name)
            role_color = (242, 148, 138, 255) if is_boss else (212, 184, 132, 255)
            draw.text((cx + 12, card_top + 235), char["role"], fill=role_color, font=f_card_role)

            c_clip = clip_by_id.get(char["id"], {})
            style_v = c_clip.get("wayang_style_similarity", 0.0)
            sil_ok = char["silhouette_metrics"]["silhouette_pass"]
            status_txt = f"Style {style_v:.1f} | {'PASS' if sil_ok else 'CHECK'}"
            status_col = (134, 239, 172, 255) if sil_ok else (252, 165, 165, 255)
            draw.text((cx + 12, card_top + 258), status_txt, fill=status_col, font=f_small)

    draw.text(
        (pad_x, h - 30),
        "wayang-jabar-lora (Peran 3 — Deployment & Game) | Unit pivot kaki: (0.5, 0.03125) | Siap impor Unity & Godot",
        fill=(165, 150, 132, 255),
        font=f_card_role,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(output_path, format="PNG")
    return output_path


def _paint_priangan_stage(width: int, height: int, warm_accent: tuple[int, int, int]) -> Image.Image:
    """Lukis latar panggung RPG bernuansa senja Priangan dan lantai panggung kayu wayang."""
    bg = Image.new("RGBA", (width, height), (20, 18, 28, 255))
    arr = np.zeros((height, width, 4), dtype=np.uint8)

    horizon_y = int(height * 0.64)
    # Gradasi langit senja ke cahaya lentera panggung.
    for y in range(horizon_y):
        t = y / max(1, horizon_y - 1)
        r = int(20 + (warm_accent[0] - 20) * (t ** 1.5))
        g = int(22 + (warm_accent[1] - 22) * (t ** 1.5))
        b = int(38 + (warm_accent[2] - 38) * (t ** 1.4))
        arr[y, :, 0] = np.clip(r, 0, 255)
        arr[y, :, 1] = np.clip(g, 0, 255)
        arr[y, :, 2] = np.clip(b, 0, 255)
        arr[y, :, 3] = 255

    # Lantai panggung kayu/batu gelap dengan kedalaman perspektif.
    for y in range(horizon_y, height):
        t = (y - horizon_y) / max(1, height - horizon_y - 1)
        arr[y, :, 0] = int(48 - 22 * t)
        arr[y, :, 1] = int(34 - 16 * t)
        arr[y, :, 2] = int(24 - 12 * t)
        arr[y, :, 3] = 255

    bg = Image.fromarray(arr, mode="RGBA")
    draw = ImageDraw.Draw(bg, "RGBA")

    # Siluet pegunungan Priangan berlapis di kejauhan.
    far_ridge = [
        (0, horizon_y),
        (140, horizon_y - 78),
        (310, horizon_y - 42),
        (520, horizon_y - 110),
        (690, horizon_y - 98),
        (880, horizon_y - 52),
        (1080, horizon_y - 95),
        (width, horizon_y - 46),
        (width, horizon_y),
    ]
    draw.polygon(far_ridge, fill=(36, 28, 36, 225))

    near_ridge = [
        (0, horizon_y),
        (190, horizon_y - 45),
        (420, horizon_y - 22),
        (640, horizon_y - 56),
        (930, horizon_y - 26),
        (1140, horizon_y - 58),
        (width, horizon_y - 18),
        (width, horizon_y),
    ]
    draw.polygon(near_ridge, fill=(28, 21, 22, 240))

    # Garis panggung kayu + aksen perspektif halus.
    draw.line((0, horizon_y, width, horizon_y), fill=(212, 168, 67, 160), width=3)
    for step in (30, 75, 130, 195):
        ly = horizon_y + step
        if ly < height:
            draw.line((0, ly, width, ly), fill=(88, 64, 42, 75), width=1)
    for vx in range(-200, width + 201, 160):
        draw.line((width // 2 + (vx - width // 2) * 0.45, horizon_y, vx, height), fill=(88, 64, 42, 55), width=1)

    return bg


def render_battle_scene_mockup(
    manifest: dict[str, Any],
    project_root: Path,
    output_path: Path,
    *,
    title: str = "PASUNDAN CHRONICLES — BATTLE SCENE MOCKUP",
    subtitle: str | None = None,
    hero_ids: tuple[str, ...] = ("01_arjuna_archer", "02_cepot_rogue", "04_sinta_mage"),
    boss_id: str = "03_rahwana_boss",
    warm_accent: tuple[int, int, int] = (122, 68, 42),
) -> Path:
    """Render mockup 2D RPG Battle Scene memakai sprite RGBA 512x512 dan potret HUD 128x128 hasil ekspor."""
    w, h = 1280, 720
    canvas = _paint_priangan_stage(w, h, warm_accent=warm_accent)
    draw = ImageDraw.Draw(canvas, "RGBA")

    by_id = {c["id"]: c for c in manifest["characters"]}
    heroes = [by_id[cid] for cid in hero_ids if cid in by_id]
    boss = by_id[boss_id] if boss_id in by_id else manifest["characters"][2]

    # Garis pijakan panggung bersama untuk seluruh karakter.
    ground_y = 548
    foot_frac = manifest["foot_baseline_y"] / manifest["canvas_size"]

    hero_slots = [
        (170, ground_y - 18, 252, False),
        (355, ground_y + 22, 268, False),
        (535, ground_y - 8, 258, False),
    ]

    # Gambar bayangan pijakan dan sprite 3 hero.
    for char, (cx, fy, spr_size, flip_x) in zip(heroes, hero_slots):
        shadow_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        sdraw = ImageDraw.Draw(shadow_layer, "RGBA")
        sdraw.ellipse((cx - 72, fy - 14, cx + 72, fy + 18), fill=(10, 8, 6, 150))
        shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=6))
        canvas = Image.alpha_composite(canvas, shadow_layer)

        spr = _resolve_asset_image(char["sprite_path"], project_root)
        if flip_x:
            spr = ImageOps.mirror(spr)
        spr_res = spr.resize((spr_size, spr_size), Image.Resampling.LANCZOS)
        paste_x = int(cx - spr_size // 2)
        paste_y = int(round(fy - spr_size * foot_frac))
        canvas.alpha_composite(spr_res, (paste_x, paste_y))

    # Gambar bayangan dan sprite Boss Rahwana di sisi kanan menghadap party hero.
    boss_cx, boss_fy, boss_size = 1010, ground_y + 12, 336
    shadow_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shadow_layer, "RGBA")
    sdraw.ellipse((boss_cx - 102, boss_fy - 18, boss_cx + 102, boss_fy + 24), fill=(10, 6, 6, 170))
    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=8))
    canvas = Image.alpha_composite(canvas, shadow_layer)

    boss_spr = ImageOps.mirror(_resolve_asset_image(boss["sprite_path"], project_root))
    boss_res = boss_spr.resize((boss_size, boss_size), Image.Resampling.LANCZOS)
    canvas.alpha_composite(boss_res, (boss_cx - boss_size // 2, int(round(boss_fy - boss_size * foot_frac))))

    draw = ImageDraw.Draw(canvas, "RGBA")
    f_banner = _load_font(15, bold=True)
    f_sub = _load_font(12, bold=False)
    f_hud_name = _load_font(14, bold=True)
    f_hud_stat = _load_font(12, bold=False)
    f_cmd = _load_font(15, bold=True)

    # Banner judul ringkas di tengah atas dengan teks rata tengah agar tidak menabrak panel HUD kiri/kanan.
    banner_x0, banner_y0, banner_x1, banner_y1 = 374, 16, 896, 70
    banner_cx = (banner_x0 + banner_x1) // 2
    _draw_rounded_box(
        draw,
        (banner_x0, banner_y0, banner_x1, banner_y1),
        radius=10,
        fill=(24, 18, 14, 224),
        outline=(212, 168, 67, 200),
        width=2,
    )
    tb_title = draw.textbbox((0, 0), title, font=f_banner)
    draw.text((banner_cx - (tb_title[2] - tb_title[0]) // 2, banner_y0 + 9), title, fill=(247, 236, 214, 255), font=f_banner)
    sub_txt = subtitle or f"Preset: {manifest['preset_label']} | 512x512 RGBA + HUD 128x128"
    tb_sub = draw.textbbox((0, 0), sub_txt, font=f_sub)
    draw.text((banner_cx - (tb_sub[2] - tb_sub[0]) // 2, banner_y0 + 32), sub_txt, fill=(214, 194, 162, 255), font=f_sub)

    # HUD Party Hero (kiri atas) memakai potret HUD 128x128 asli.
    for idx, char in enumerate(heroes):
        hy = 18 + idx * 78
        _draw_rounded_box(draw, (18, hy, 358, hy + 68), radius=10, fill=(26, 20, 16, 228), outline=(212, 168, 67, 195), width=2)
        portrait = _resolve_asset_image(char["portrait_path"], project_root)
        _draw_portrait_badge(canvas, portrait, 24, hy + 6, 56, border_color=(212, 168, 67, 235))
        draw = ImageDraw.Draw(canvas, "RGBA")

        hp_max = char["stats"]["hp"]
        mp_max = char["stats"]["mp"]
        hp_cur = int(round(hp_max * (0.92 - 0.08 * idx)))
        mp_cur = int(round(mp_max * (0.85 - 0.06 * idx)))

        draw.text((90, hy + 8), f"{char['name']}", fill=(248, 240, 225, 255), font=f_hud_name)
        draw.text((238, hy + 10), f"HP {hp_cur}/{hp_max}", fill=(167, 243, 208, 255), font=f_hud_stat)
        _draw_bar(draw, 90, hy + 30, 254, 11, hp_cur / max(1, hp_max), (46, 164, 102, 255))
        _draw_bar(draw, 90, hy + 46, 254, 9, mp_cur / max(1, mp_max), (56, 134, 212, 255))

    # HUD Boss Rahwana (kanan atas) memakai potret HUD 128x128 asli.
    _draw_rounded_box(draw, (912, 18, 1262, 112), radius=12, fill=(38, 16, 16, 232), outline=(214, 72, 62, 235), width=2)
    boss_portrait = _resolve_asset_image(boss["portrait_path"], project_root)
    _draw_portrait_badge(canvas, boss_portrait, 1180, 26, 74, border_color=(214, 72, 62, 245), bg_color=(52, 20, 20, 255))
    draw = ImageDraw.Draw(canvas, "RGBA")
    boss_hp = boss["stats"]["hp"]
    draw.text((928, 28), f"BOSS — {boss['name'].upper()}", fill=(254, 226, 226, 255), font=f_hud_name)
    draw.text((928, 49), f"{boss['role']}  |  HP {int(boss_hp * 0.78)}/{boss_hp}", fill=(252, 165, 165, 255), font=f_hud_stat)
    _draw_bar(draw, 928, 72, 238, 15, 0.78, (206, 54, 48, 255))
    draw.text((928, 92), f"Jurus: {boss['stats']['skill']}", fill=(238, 198, 156, 255), font=f_hud_stat)

    # Panel aksi RPG di bagian bawah layar.
    bar_y = 602
    _draw_rounded_box(draw, (24, bar_y, w - 24, h - 18), radius=12, fill=(24, 18, 14, 238), outline=(212, 168, 67, 210), width=2)

    cmds = [
        ("SERANG", (176, 52, 46, 255)),
        ("JURUS PUSAKA", (196, 144, 42, 255)),
        ("BERTAHAN", (46, 112, 108, 255)),
        ("ITEM", (78, 64, 52, 255)),
    ]
    btn_x = 42
    for label, fill_col in cmds:
        btn_w = 152 if len(label) > 8 else 118
        _draw_rounded_box(
            draw,
            (btn_x, bar_y + 22, btn_x + btn_w, bar_y + 76),
            radius=8,
            fill=fill_col,
            outline=(244, 220, 162, 200),
            width=2,
        )
        tb = draw.textbbox((0, 0), label, font=f_cmd)
        tw = tb[2] - tb[0]
        th = tb[3] - tb[1]
        draw.text((btn_x + (btn_w - tw) // 2, bar_y + 22 + (54 - th) // 2 - 2), label, fill=(252, 248, 240, 255), font=f_cmd)
        btn_x += btn_w + 14

    active_hero = heroes[0] if heroes else manifest["characters"][0]
    draw.text(
        (btn_x + 18, bar_y + 22),
        f"Giliran {active_hero['name']} ({active_hero['role']})",
        fill=(246, 224, 162, 255),
        font=f_banner,
    )
    draw.text(
        (btn_x + 18, bar_y + 48),
        f"Siap melancarkan {active_hero['stats']['skill']} melawan {boss['name']}! Seluruh kaki karakter sejajar di lantai.",
        fill=(228, 218, 204, 255),
        font=f_sub,
    )
    draw.text(
        (btn_x + 18, bar_y + 72),
        "Aset: PNG RGBA 512x512 (rembg) + Potret HUD 128x128 | Pivot kaki seragam (0.5, 0.03125)",
        fill=(172, 158, 140, 255),
        font=f_hud_stat,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(output_path, format="PNG")
    return output_path


def render_silhouette_and_alignment_sheet(
    manifests: list[tuple[str, dict[str, Any]]],
    project_root: Path,
    output_path: Path,
) -> Path:
    """Visualisasi grid sprite RGBA + siluet + garis tapak kaki y=496 untuk audit kelayakan game."""
    n_modes = len(manifests)
    n_chars = len(manifests[0][1]["characters"])
    n_rows = n_modes * 2

    fig, axes = plt.subplots(n_rows, n_chars, figsize=(n_chars * 2.45, n_rows * 2.35), dpi=150)
    axes_arr = np.atleast_2d(axes)

    for m_idx, (mode_title, manifest) in enumerate(manifests):
        spr_row = m_idx * 2
        sil_row = m_idx * 2 + 1
        foot_y = manifest["foot_baseline_y"]

        for c_idx, char in enumerate(manifest["characters"]):
            spr_img = _resolve_asset_image(char["sprite_path"], project_root)
            sil_img = _resolve_asset_image(char["silhouette_path"], project_root)

            # Tampilkan sprite di atas papan catur halus agar transparansi RGBA terlihat jelas.
            checker = _make_checkerboard(spr_img.size, tile=16)
            spr_vis = Image.alpha_composite(checker, spr_img).convert("RGB")

            ax_s = axes_arr[spr_row, c_idx]
            ax_s.imshow(spr_vis)
            ax_s.axhline(foot_y, color="#DC2626", linestyle="--", linewidth=1.2, alpha=0.85)
            ax_s.set_xticks([])
            ax_s.set_yticks([])
            if m_idx == 0:
                ax_s.set_title(char["name"], fontsize=9.5, fontweight="bold")
            if c_idx == 0:
                ax_s.set_ylabel(f"{mode_title}\n(RGBA 512)", fontsize=8.5, fontweight="bold")

            sm = char["silhouette_metrics"]
            ax_k = axes_arr[sil_row, c_idx]
            ax_k.imshow(sil_img.convert("RGB"))
            ax_k.axhline(foot_y, color="#DC2626", linestyle="--", linewidth=1.2, alpha=0.85)
            ax_k.set_xticks([])
            ax_k.set_yticks([])
            tag = "PASS" if sm["silhouette_pass"] else "CHECK"
            tag_color = "#15803D" if sm["silhouette_pass"] else "#B91C1C"
            ax_k.set_xlabel(
                f"{tag} | Cov {sm['foreground_coverage_pct']:.0f}% | Dev {sm['foot_deviation_px']}px",
                fontsize=7.6,
                color=tag_color,
                fontweight="bold",
            )
            if c_idx == 0:
                ax_k.set_ylabel(f"{mode_title}\n(Siluet)", fontsize=8.5, fontweight="bold")

    fig.suptitle(
        "Uji Potongan RGBA (rembg), Alignment Garis Kaki (y=495, margin 16px), & Keterbacaan Siluet 6 Karakter",
        fontsize=12.5,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _make_checkerboard(size: tuple[int, int], tile: int = 16) -> Image.Image:
    w, h = size
    y_idx = np.arange(h)[:, None] // tile
    x_idx = np.arange(w)[None, :] // tile
    grid = (x_idx + y_idx) % 2
    arr = np.empty((h, w, 4), dtype=np.uint8)
    arr[grid == 0] = (232, 228, 220, 255)
    arr[grid == 1] = (212, 206, 196, 255)
    return Image.fromarray(arr, mode="RGBA")


def render_hud_portraits_showcase(
    manifests: list[tuple[str, dict[str, Any]]],
    project_root: Path,
    output_path: Path,
) -> Path:
    """Tampilkan seluruh ikon potret HUD 128x128 RGBA dalam satu grid perbandingan."""
    n_rows = len(manifests)
    n_cols = len(manifests[0][1]["characters"])

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 2.0, n_rows * 2.2), dpi=150)
    axes_arr = np.atleast_2d(axes)

    for r_idx, (title, manifest) in enumerate(manifests):
        for c_idx, char in enumerate(manifest["characters"]):
            port = _resolve_asset_image(char["portrait_path"], project_root)
            bg = Image.new("RGBA", port.size, (38, 29, 22, 255))
            vis = Image.alpha_composite(bg, port).convert("RGB")
            ax = axes_arr[r_idx, c_idx]
            ax.imshow(vis)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#D4A843" if r_idx > 0 else "#9CA3AF")
                spine.set_linewidth(2.2)
            if r_idx == 0:
                ax.set_title(char["name"], fontsize=9, fontweight="bold")
            if c_idx == 0:
                ax.set_ylabel(title, fontsize=8.5, fontweight="bold")

    fig.suptitle("Ikon Potret HUD 128x128 RGBA — Fokus Wajah & Mahkota (Makuta / Siger)", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def render_roster_metrics_dashboard(
    mode_results: list[tuple[str, dict[str, Any], dict[str, Any]]],
    output_path: Path,
) -> Path:
    """Plot heatmap konsistensi CLIP 6x6 per mode + grafik batang perbandingan kelayakan game."""
    n_modes = len(mode_results)
    fig = plt.figure(figsize=(14.5, 8.2), dpi=155)
    gs = fig.add_gridspec(2, n_modes, height_ratios=[1.15, 1.0], hspace=0.38, wspace=0.28)

    short_labels = ["Arjuna", "Cepot", "Rahwana", "Sinta", "Hanoman", "Cyber"]

    for idx, (label, _manifest, clip_res) in enumerate(mode_results):
        ax = fig.add_subplot(gs[0, idx])
        mat = np.asarray(clip_res["pairwise_matrix"], dtype=np.float64)
        im = ax.imshow(mat, vmin=50, vmax=100, cmap="YlOrRd")
        ax.set_xticks(range(len(short_labels)))
        ax.set_yticks(range(len(short_labels)))
        ax.set_xticklabels(short_labels, rotation=32, ha="right", fontsize=8)
        ax.set_yticklabels(short_labels, fontsize=8)
        ax.set_title(
            f"{label}\nRoster Consistency: {clip_res['roster_style_consistency_mean']:.1f}",
            fontsize=9.8,
            fontweight="bold",
        )
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                txt_col = "white" if val >= 82 else "#1F2937"
                ax.text(j, i, f"{val:.0f}", ha="center", va="center", fontsize=7.2, color=txt_col)
        if idx == n_modes - 1:
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="CLIP Sim x100")

    ax_bar = fig.add_subplot(gs[1, :])
    metric_names = [
        "CLIP Roster Consistency",
        "Wayang Style Similarity",
        "CLIP Text Alignment",
        "Sprite Readiness Score",
    ]
    x = np.arange(len(metric_names))
    bar_w = 0.24
    colors = ["#6B7280", "#B91C1C", "#0F766E"]

    for idx, (label, manifest, clip_res) in enumerate(mode_results):
        vals = [
            clip_res["roster_style_consistency_mean"],
            clip_res["avg_wayang_style_similarity"],
            clip_res["avg_clip_text_score"],
            manifest["summary"]["avg_readiness_score"],
        ]
        offset = (idx - (n_modes - 1) / 2.0) * bar_w
        bars = ax_bar.bar(x + offset, vals, bar_w, label=label, color=colors[idx % len(colors)])
        for bar in bars:
            bh = bar.get_height()
            ax_bar.text(bar.get_x() + bar.get_width() / 2.0, bh + 1.1, f"{bh:.1f}", ha="center", va="bottom", fontsize=8)

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(metric_names, fontsize=9.5, fontweight="bold")
    ax_bar.set_ylim(0, 114)
    ax_bar.set_ylabel("Skor (0 - 100)")
    ax_bar.set_title("Perbandingan Kelayakan Aset Game & Konsistensi Gaya CLIP (Before vs Puppet 0.85 vs 2D RPG 0.60)", fontweight="bold")
    ax_bar.legend(loc="upper center", ncol=n_modes, fontsize=9)
    ax_bar.grid(axis="y", alpha=0.25)

    fig.suptitle("Evaluasi Konsistensi Roster CLIP & Kelayakan Aset Sprite Game", fontsize=13, fontweight="bold")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path
