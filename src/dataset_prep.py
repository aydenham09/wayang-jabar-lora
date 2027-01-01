"""Helper Peran 1 (Dataset & EDA) untuk proyek wayang-jabar-lora.

Modul ini menyediakan utilitas untuk:
1. Mengumpulkan katalog foto studio Wayang Golek berwarna dari tiga sumber
   museum berlisensi terbuka (tanpa Google Images):
   - Auckland War Memorial Museum via DigitalNZ Open API (URL `/images/medium/`,
     lisensi CC BY / Open Share)
   - Victoria and Albert Museum London via Collections API v2 + IIIF Open Access
   - Tropenmuseum / Wereldmuseum Amsterdam via Wikimedia Commons (CC BY-SA 3.0)
2. Menolak otomatis item berlisensi tertutup ("All rights reserved", hak cipta
   tidak jelas/undetermined, dll.).
3. Mengunduh gambar mentah ke `data/raw/` dengan jeda polite dan penanganan
   header `Retry-After` saat terkena HTTP 429 / 503.
4. Memvalidasi kualitas gambar studio berwarna menggunakan persentil ke-90
   chroma per piksel (`p90 >= 10.0`) agar foto studio berlatar putih tetap lolos
   sementara foto arsip hitam-putih ditolak.
5. Menyimpan/memuat katalog `data/metadata/dataset_sources.yaml` dan menyusun
   ringkasan EDA serta contact sheet.
"""

from __future__ import annotations

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
import io
import json
import logging
from pathlib import Path
import random
import re
import time
from typing import Any, Sequence
from urllib.parse import urlsplit, urlunsplit

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError
import requests
import yaml

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Konstanta Endpoint & Kebijakan Lisensi
# ---------------------------------------------------------------------------

DEFAULT_USER_AGENT = (
    "WayangJabarLoRA/1.0 "
    "(https://github.com/aydenham09/wayang-jabar-lora; "
    "Academic Research Project - Telkom University) "
    "python-requests"
)

DIGITALNZ_API_URL = "https://api.digitalnz.org/v3/records.json"
VA_SEARCH_API_URL = "https://api.vam.ac.uk/v2/objects/search"
VA_OBJECT_API_URL = "https://api.vam.ac.uk/v2/object/{system_number}"
VA_IIIF_IMAGE_TEMPLATE = (
    "https://framemark.vam.ac.uk/collections/{image_id}/full/!1024,1024/0/default.jpg"
)
WIKIMEDIA_API_URL = "https://commons.wikimedia.org/w/api.php"
WIKIMEDIA_WERELDMUSEUM_CATEGORY = (
    "Category:Wayang golek in the Wereldmuseum Amsterdam"
)

SOURCE_AUCKLAND = "Auckland War Memorial Museum (DigitalNZ Open API)"
SOURCE_VA = "Victoria and Albert Museum London (IIIF Open Access)"
SOURCE_TROPENMUSEUM = "Tropenmuseum / Wereldmuseum Amsterdam (Wikimedia Commons)"

TRIGGER_TOKEN = "wynggolek_sunda"
TARGET_IMAGE_SIZE = 512

DEFAULT_CATALOG_PATH = Path("data/metadata/dataset_sources.yaml")
DEFAULT_OVERRIDES_PATH = Path("data/metadata/caption_overrides.yaml")
DEFAULT_ANALYSIS_PATH = Path("data/metadata/dataset_analysis.json")
DEFAULT_RAW_DIR = Path("data/raw")
DEFAULT_PROCESSED_DIR = Path("data/processed")
DEFAULT_METADATA_JSONL_PATH = Path("data/processed/metadata.jsonl")
DEFAULT_EDA_PLOT_PATH = Path("outputs/plots/dataset_eda.png")
DEFAULT_PREVIEW_GRID_PATH = Path("outputs/plots/dataset_preview_grid.png")

REQUIRED_CATALOG_FIELDS: tuple[str, ...] = (
    "id",
    "title",
    "source",
    "license",
    "url",
    "character_hint",
)

# Pola lisensi tertutup yang HARUS ditolak otomatis
CLOSED_LICENSE_PATTERNS: tuple[str, ...] = (
    "all rights reserved",
    "copyright undetermined",
    "untraced rights owner",
    "in copyright",
    "restricted",
    "proprietary",
    "no reuse",
    "not open",
)

# Pola lisensi terbuka museum yang diizinkan
OPEN_LICENSE_PATTERNS: tuple[str, ...] = (
    "cc by",
    "cc-by",
    "cc0",
    "creative commons",
    "public domain",
    "open share",
    "open access",
    "iiif open access",
)

# Kata kunci non-boneka utuh yang disaring agar dataset fokus pada foto studio boneka utuh
EXCLUDED_PART_KEYWORDS: tuple[str, ...] = (
    "hoofd van",
    "head of a",
    "head has separated",
    "puppet rod",
    "onderdeel van",
    "deel van",
    "doos",
    "kist",
    "standaard",
    "poppenspeler",
    "dalang",
    "groepsportret",
    "voorstelling",
    "een paard",
    "kostuum",
    "hoofdtooi",
    "staf",
)

# Prioritas tokoh ikonik Wayang Golek Jawa Barat / Sunda & Purwa di Tropenmuseum
TROPENMUSEUM_PRIORITY_KEYWORDS: tuple[str, ...] = (
    "cepot",
    "semar",
    "gareng",
    "petruk",
    "bagong",
    "gatot kaca",
    "gatut kaca",
    "arjuna",
    "bima",
    "kresna",
    "srikandi",
    "drupadi",
    "sinta",
    "subadra",
    "hanoman",
    "hanuman",
    "dasamuka",
    "kumbakarna",
    "cakil",
    "baladewa",
    "darmakusuma",
    "batara guru",
    "batara narada",
    "batara bayu",
    "buta terong",
    "karna",
    "bisma",
    "durna",
    "togog",
    "abimanyu",
    "rama",
    "banowati",
    "setyaki",
    "subali",
    "sugriwa",
    "antareja",
    "indrajit",
    "nakula",
    "sadewa",
)

# ---------------------------------------------------------------------------
# Utilitas HTTP Polite & Penanganan HTTP 429 (Retry-After)
# ---------------------------------------------------------------------------


def build_http_session(user_agent: str = DEFAULT_USER_AGENT) -> requests.Session:
    """Buat `requests.Session` dengan header `User-Agent` yang sopan dan deskriptif."""
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": user_agent,
            "Accept": "application/json, image/jpeg, image/png, */*;q=0.8",
        }
    )
    return session


def parse_retry_after(header_value: str | None) -> float | None:
    """Urai nilai header HTTP `Retry-After` (detik integer atau tanggal HTTP)."""
    if not header_value:
        return None
    raw = header_value.strip()
    if not raw:
        return None
    try:
        seconds = float(raw)
        return max(0.0, seconds)
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        return max(0.0, delta)
    except (TypeError, ValueError):
        return None


def polite_get(
    session: requests.Session,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    delay_sec: float = 0.5,
    max_retries: int = 5,
    base_backoff: float = 2.0,
    timeout: int = 30,
) -> requests.Response:
    """Lakukan HTTP GET dengan jeda polite dan penanganan `Retry-After` untuk HTTP 429/503.

    Parameters
    ----------
    session : requests.Session
        Sesi HTTP aktif.
    url : str
        URL tujuan.
    params : dict | None
        Parameter query string opsional.
    headers : dict | None
        Header tambahan opsional.
    delay_sec : float
        Jeda minimal sebelum request agar tidak membebani server museum/Wikimedia.
    max_retries : int
        Jumlah percobaan ulang maksimum saat terkena 429/503 atau error jaringan sementara.
    base_backoff : float
        Basis backoff eksponensial (detik) jika `Retry-After` tidak tersedia.
    timeout : int
        Batas waktu tunggu koneksi/baca per request (detik).
    """
    last_exc: Exception | None = None
    last_resp: requests.Response | None = None

    for attempt in range(max_retries + 1):
        if delay_sec > 0 and attempt == 0:
            time.sleep(delay_sec)

        try:
            resp = session.get(url, params=params, headers=headers, timeout=timeout)
            last_resp = resp
        except requests.RequestException as exc:
            last_exc = exc
            if attempt >= max_retries:
                raise
            wait_sec = base_backoff * (2**attempt) + random.uniform(0.1, 0.6)
            logger.warning(
                "Network error saat mengakses %s (%s). Mengulang dalam %.1f dtk (attempt %d/%d).",
                url,
                exc,
                wait_sec,
                attempt + 1,
                max_retries,
            )
            time.sleep(wait_sec)
            continue

        if resp.status_code in (429, 503):
            if attempt >= max_retries:
                return resp
            retry_after = parse_retry_after(resp.headers.get("Retry-After"))
            backoff = base_backoff * (2**attempt)
            wait_sec = (retry_after if retry_after is not None else backoff) + random.uniform(
                0.25, 0.85
            )
            logger.warning(
                "HTTP %d dari %s (Retry-After=%r). Menunggu %.1f dtk sebelum retry %d/%d.",
                resp.status_code,
                url,
                resp.headers.get("Retry-After"),
                wait_sec,
                attempt + 1,
                max_retries,
            )
            time.sleep(wait_sec)
            continue

        return resp

    if last_resp is not None:
        return last_resp
    assert last_exc is not None
    raise last_exc


# ---------------------------------------------------------------------------
# Validasi Lisensi, Normalisasi URL & Ekstraksi Character Hint
# ---------------------------------------------------------------------------


def is_open_license(
    license_text: str | None,
    usage: Sequence[str] | None = None,
) -> tuple[bool, str]:
    """Validasi apakah lisensi item bersifat terbuka.

    Item dengan `"All rights reserved"` atau status hak cipta tertutup / tidak jelas
    ditolak secara otomatis.

    Returns
    -------
    tuple[bool, str]
        `(True, alasan_diterima)` jika lisensi terbuka terverifikasi,
        `(False, alasan_ditolak)` jika tertutup atau tidak terverifikasi.
    """
    lic_norm = (license_text or "").strip().lower()
    usage_list = [str(u).strip().lower() for u in (usage or []) if str(u).strip()]
    combined = f"{lic_norm} {' '.join(usage_list)}".strip()

    if not combined:
        return False, "rejected: lisensi kosong / tidak tersedia"

    # Prioritas 1: Tolak otomatis semua lisensi tertutup (termasuk "All rights reserved")
    for pattern in CLOSED_LICENSE_PATTERNS:
        if pattern in combined:
            return False, f"rejected: lisensi tertutup ({pattern})"

    if usage_list and all(u in {"unknown", "none"} for u in usage_list):
        return False, "rejected: status penggunaan tidak diketahui (unknown)"

    # Prioritas 2: Terima hanya jika memuat penanda lisensi terbuka eksplisit
    for pattern in OPEN_LICENSE_PATTERNS:
        if pattern in lic_norm:
            return True, f"accepted: {pattern}"

    # Khusus DigitalNZ Open Share (usage mengandung "share" dan tidak ada klausul tertutup)
    if "share" in usage_list and "all rights reserved" not in combined:
        return True, "accepted: open share (DigitalNZ usage=Share)"

    return False, f"rejected: lisensi tidak terverifikasi terbuka ({license_text!r})"


def normalize_auckland_image_url(url: str) -> str:
    """Pastikan URL gambar Auckland Museum menggunakan `/images/medium/` agar tidak terkena HTTP 403."""
    if not url:
        return url
    normalized = url.strip()
    if "aucklandmuseum.com" in normalized:
        normalized = normalized.replace("/images/large/", "/images/medium/")
        normalized = normalized.replace("/images/small/", "/images/medium/")
    return normalized


def clean_wikimedia_url(url: str) -> str:
    """Bersihkan parameter query pelacakan (`utm_*`) dari URL file Wikimedia Commons."""
    if not url:
        return url
    parts = urlsplit(url.strip())
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))


def extract_character_hint(title: str, description: str = "") -> str:
    """Ekstrak petunjuk nama tokoh / arketipe Wayang Golek dari judul & deskripsi museum."""
    title_clean = (title or "").strip()
    desc_clean = re.sub(r"<[^>]+>", " ", (description or "")).strip()
    desc_clean = re.sub(r"\s+", " ", desc_clean)

    # 1. Pola Auckland Museum: "<Nama Tokoh>, a Wayang Golek puppet."
    m_auck = re.match(
        r"^([A-Z][A-Za-z0-9'/\-\s]{1,45}?),\s+a\s+Wayang\s+Golek\s+puppet",
        desc_clean,
        flags=re.IGNORECASE,
    )
    if m_auck:
        name = m_auck.group(1).strip()
        return name.replace("/", " / ")

    # 2. Pola Tropenmuseum (Belanda): "voorstellende <Tokoh> TMnr ..." atau "mogelijk <Tokoh> TMnr ..."
    tm_clean = re.sub(r"^File:", "", title_clean, flags=re.IGNORECASE)
    tm_clean = re.sub(r"\.(jpg|jpeg|png)$", "", tm_clean, flags=re.IGNORECASE)
    tm_clean = re.sub(r"\s+TMnr\s+.*$", "", tm_clean, flags=re.IGNORECASE)

    m_tm = re.search(
        r"(?:voorstellende|voorstellend|voorstellede|voorstellene|mogelijk(?:\s+voorstellende)?)\s+(.+)$",
        tm_clean,
        flags=re.IGNORECASE,
    )
    if m_tm:
        raw_name = m_tm.group(1).strip(" ,.-")
        # Bersihkan frasa penjelas bahasa Belanda umum
        raw_name = re.sub(
            r"^(?:de\s+prins|de\s+reus|de\s+apengeneraal|de\s+aap|de\s+vorst|de\s+bediende|"
            r"prinses|een\s+regerend\s+vorst\s+voorstellend\s+mogelijk|mogelijk)\s+",
            "",
            raw_name,
            flags=re.IGNORECASE,
        )
        raw_name = re.sub(r"\s+koningin\s+van\s+de\s+onderwereld$", "", raw_name, flags=re.IGNORECASE)
        raw_name = re.sub(r"\s+een\s+van\s+de\s+Pandawas.*$", "", raw_name, flags=re.IGNORECASE)
        raw_name = re.sub(r"\s+de\s+clowneske\s+bediende.*$", "", raw_name, flags=re.IGNORECASE)
        raw_name = re.sub(r"\s+maar\s+mogelijk\s+.*$", "", raw_name, flags=re.IGNORECASE)
        raw_name = re.sub(r"\s+of\s+", " / ", raw_name, flags=re.IGNORECASE)
        raw_name = raw_name.strip(" ,.-")
        if raw_name:
            return _normalize_wayang_name(raw_name)

    # Pola Tropenmuseum khusus "Semar de clowneske ..." di tengah judul
    m_tm_mid = re.search(
        r"van\s+hout\s+([A-Z][A-Za-z\s]{2,35}?)\s+(?:de\s+clowneske|voorstellend)",
        tm_clean,
    )
    if m_tm_mid:
        return _normalize_wayang_name(m_tm_mid.group(1).strip())

    # 3. Pola V&A: "possibly representing <Tokoh>" / "representing <Tokoh>" / "monkey-god <Tokoh>"
    va_text = f"{title_clean}. {desc_clean}"
    m_va = re.search(
        r"(?:possibly\s+)?representing\s+(?:the\s+monkey\s+god\s+)?([A-Z][A-Za-z\(\)\-\s]{2,40}?)(?:[.,;]|$)",
        va_text,
    )
    if m_va:
        return _normalize_wayang_name(m_va.group(1).strip())

    m_monkey = re.search(r"monkey[- ]god\s+([A-Za-z]+)", va_text, flags=re.IGNORECASE)
    if m_monkey:
        return _normalize_wayang_name(m_monkey.group(1).strip())

    # 4. Fallback arketipe berdasarkan warna wajah / ciri fisik
    low = va_text.lower()
    if "red face" in low or "face painted red" in low or "rood gezicht" in low:
        return "Tokoh Wayang Golek (berwajah merah / gagah)"
    if "white face" in low or "face painted white" in low or "wit gezicht" in low:
        return "Tokoh Wayang Golek (berwajah putih / halus)"
    if "pink skirt" in low or "female" in low or "vrouw" in low or "prinses" in low:
        return "Tokoh Wayang Golek (putri / perempuan)"
    if "clown" in low:
        return "Punakawan / Tokoh Wayang Golek"
    return "Tokoh Wayang Golek (anonim)"


def _normalize_wayang_name(raw_name: str) -> str:
    """Standarkan beberapa ejaan nama tokoh Wayang Golek yang lazim."""
    cleaned = re.sub(r"\s+", " ", raw_name).strip()
    replacements = {
        "Ghatotkacha": "Gatotkaca",
        "Gatot Kaca": "Gatotkaca",
        "Gatut Kaca": "Gatotkaca",
        "Hamunan": "Hanoman",
        "Hanuman": "Hanoman",
        "Bhima": "Bima",
        "Suyodhana (Duryodhana)": "Duryodhana (Suyodhana)",
        "Sabda Palon / Cepot": "Cepot (Astrajingga / Sabda Palon)",
        "Cantrik / Bagong": "Bagong (Cantrik)",
        "Lurah Semar": "Semar",
        "Nala Gareng": "Gareng (Nala Gareng)",
        "Sita": "Shinta",
        "Sinta": "Shinta",
    }
    for old, new in replacements.items():
        if cleaned.lower() == old.lower():
            return new
    return cleaned


def _format_auckland_license(rights: str, usage: Sequence[str]) -> str:
    """Standarkan string lisensi terbuka untuk item Auckland War Memorial Museum."""
    r_low = (rights or "").lower()
    if "cc by 4.0" in r_low or "cc-by 4.0" in r_low:
        return "CC BY 4.0 (Auckland Museum)"
    if "cc by" in r_low or "cc-by" in r_low:
        return "CC BY (Auckland Museum)"
    if any(str(u).lower() == "share" for u in usage):
        return "Open Share (DigitalNZ / Auckland Museum)"
    return rights.strip() or "Open Share"


# ---------------------------------------------------------------------------
# Pengumpul Metadata dari 3 Sumber Museum Berlisensi Terbuka
# ---------------------------------------------------------------------------


def fetch_auckland_digitalnz(
    query: str = "wayang golek",
    *,
    limit: int = 40,
    delay_sec: float = 0.25,
    session: requests.Session | None = None,
) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    """Ambil kandidat Wayang Golek dari Auckland War Memorial Museum via DigitalNZ Open API.

    Semua item non-terbuka (termasuk Waikato Museum berlisensi `"All rights reserved"`
    serta item berstatus hak cipta `"Copyright undetermined"`) ditolak otomatis dan
    dicatat ke daftar `rejected` untuk audit.
    """
    sess = session or build_http_session()
    accepted: list[dict[str, str]] = []
    rejected: list[dict[str, Any]] = []
    seen_urls: set[str] = set()

    page = 1
    per_page = 100
    while True:
        resp = polite_get(
            sess,
            DIGITALNZ_API_URL,
            params={"text": query, "per_page": per_page, "page": page},
            delay_sec=delay_sec,
        )
        resp.raise_for_status()
        payload = resp.json().get("search", {})
        results = payload.get("results", [])
        if not results:
            break

        for rec in results:
            rec_id = rec.get("id")
            partners = rec.get("content_partner") or []
            partner_str = ", ".join(partners) if partners else "Unknown Partner"
            rights = rec.get("rights") or ""
            usage = rec.get("usage") or []
            copyright_list = rec.get("copyright") or []
            raw_title = (rec.get("title") or "Wayang Golek puppet").strip()
            desc = (rec.get("description") or "").replace("\n", " ").strip()

            # Gabungkan rights + copyright agar klausul "All rights reserved" pasti terdeteksi
            combined_license_text = " | ".join(
                part for part in [rights, *copyright_list] if part
            )
            ok_lic, lic_reason = is_open_license(combined_license_text, usage=usage)
            if not ok_lic:
                rejected.append(
                    {
                        "source_record_id": str(rec_id),
                        "partner": partner_str,
                        "title": raw_title,
                        "license_raw": combined_license_text or "N/A",
                        "usage_raw": usage,
                        "reason": lic_reason,
                    }
                )
                continue

            # Fokus hanya pada koleksi Auckland War Memorial Museum
            if "auckland" not in partner_str.lower():
                rejected.append(
                    {
                        "source_record_id": str(rec_id),
                        "partner": partner_str,
                        "title": raw_title,
                        "license_raw": combined_license_text,
                        "usage_raw": usage,
                        "reason": "rejected: bukan koleksi Auckland War Memorial Museum",
                    }
                )
                continue

            # Saring item rusak / hanya tongkat / kepala terlepas
            text_check = f"{raw_title} {desc}".lower()
            if any(bad in text_check for bad in EXCLUDED_PART_KEYWORDS):
                rejected.append(
                    {
                        "source_record_id": str(rec_id),
                        "partner": partner_str,
                        "title": raw_title,
                        "license_raw": combined_license_text,
                        "usage_raw": usage,
                        "reason": "rejected: bukan foto boneka utuh (bagian/terpisah)",
                    }
                )
                continue

            img_url = rec.get("large_thumbnail_url") or rec.get("thumbnail_url") or ""
            img_url = normalize_auckland_image_url(img_url)
            if not img_url or img_url in seen_urls:
                continue
            seen_urls.add(img_url)

            char_hint = extract_character_hint(raw_title, desc)
            display_title = (
                f"Wayang Golek puppet: {char_hint} (Auckland Museum, DigitalNZ #{rec_id})"
                if raw_title.lower() == "puppet"
                else f"{raw_title} (Auckland Museum, DigitalNZ #{rec_id})"
            )

            accepted.append(
                {
                    "id": f"auckland_{len(accepted) + 1:03d}",
                    "title": display_title,
                    "source": SOURCE_AUCKLAND,
                    "license": _format_auckland_license(rights, usage),
                    "url": img_url,
                    "character_hint": char_hint,
                }
            )
            if len(accepted) >= limit:
                break

        total_count = int(payload.get("result_count") or 0)
        if len(accepted) >= limit or page * per_page >= total_count:
            break
        page += 1

    return accepted, rejected


def fetch_va_iiif(
    query: str = '"wayang golek"',
    *,
    limit: int = 12,
    delay_sec: float = 0.25,
    session: requests.Session | None = None,
) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    """Ambil kandidat Wayang Golek dari Victoria and Albert Museum London via IIIF Open Access."""
    sess = session or build_http_session()
    accepted: list[dict[str, str]] = []
    rejected: list[dict[str, Any]] = []
    seen_image_ids: set[str] = set()

    resp = polite_get(
        sess,
        VA_SEARCH_API_URL,
        params={"q": query, "images_exist": 1, "page_size": 100},
        delay_sec=delay_sec,
    )
    resp.raise_for_status()
    records = resp.json().get("records", [])

    for rec in records:
        sys_num = rec.get("systemNumber")
        img_id = rec.get("_primaryImageId")
        if not sys_num or not img_id or img_id in seen_image_ids:
            continue

        # Ambil detail objek untuk judul, deskripsi fisik, dan verifikasi bukan bagian terpisah
        detail_resp = polite_get(
            sess,
            VA_OBJECT_API_URL.format(system_number=sys_num),
            delay_sec=delay_sec,
        )
        detail_record: dict[str, Any] = {}
        if detail_resp.status_code == 200:
            detail_record = detail_resp.json().get("record", {})

        primary_title = (rec.get("_primaryTitle") or "").strip()
        brief_desc = (detail_record.get("briefDescription") or "").strip()
        phys_desc = (detail_record.get("physicalDescription") or "").strip()
        title_clean = primary_title or brief_desc or f"Wayang Golek puppet (V&A {sys_num})"
        title_clean = re.sub(r"\s+", " ", title_clean).strip()

        check_text = f"{title_clean} {brief_desc}".lower()
        # Tolak item khusus kepala saja atau foto grup jamak ("Puppets, ...")
        if any(bad in check_text for bad in EXCLUDED_PART_KEYWORDS) or re.match(
            r"^puppets\b", brief_desc.lower()
        ):
            rejected.append(
                {
                    "source_record_id": sys_num,
                    "partner": SOURCE_VA,
                    "title": title_clean,
                    "license_raw": "V&A IIIF Open Access (Non-Commercial Research)",
                    "reason": "rejected: kepala saja atau foto grup multi-boneka",
                }
            )
            continue

        license_label = "V&A IIIF Open Access (Non-Commercial Research)"
        ok_lic, lic_reason = is_open_license(license_label)
        if not ok_lic:
            rejected.append(
                {
                    "source_record_id": sys_num,
                    "partner": SOURCE_VA,
                    "title": title_clean,
                    "license_raw": license_label,
                    "reason": lic_reason,
                }
            )
            continue

        seen_image_ids.add(img_id)
        iiif_url = VA_IIIF_IMAGE_TEMPLATE.format(image_id=img_id)
        char_hint = extract_character_hint(title_clean, f"{brief_desc} {phys_desc}")

        accepted.append(
            {
                "id": f"va_{len(accepted) + 1:03d}",
                "title": f"{title_clean} (V&A {sys_num})",
                "source": SOURCE_VA,
                "license": license_label,
                "url": iiif_url,
                "character_hint": char_hint,
            }
        )
        if len(accepted) >= limit:
            break

    return accepted, rejected


def _tropenmuseum_priority_score(item: dict[str, Any]) -> tuple[int, int, str]:
    """Beri skor prioritas agar koleksi Tropenmuseum kaya variasi tokoh ikonik Wayang Golek."""
    title_low = item["raw_title"].lower()
    desc_low = item["raw_desc"].lower()

    # Prioritas 0: Tokoh ikonik Sunda / Punakawan / Pandawa / Ramayana dengan judul spesifik
    for rank, kw in enumerate(TROPENMUSEUM_PRIORITY_KEYWORDS):
        if kw in title_low:
            # Utamakan koleksi seri TMnr 4283-* atau 8-* yang punya foto studio 800x800 bersih
            # dan hindari catatan "body does not match the head"
            mismatch_penalty = 50 if "does not match the head" in desc_low else 0
            return (0 + mismatch_penalty, rank, title_low)

    # Prioritas 1: Item dengan nama tokoh eksplisit ("voorstellende ...")
    if "voorstellend" in title_low and "does not match the head" not in desc_low:
        return (100, 0, title_low)

    # Prioritas 2: Lainnya
    return (200, 0, title_low)


def fetch_wikimedia_tropenmuseum(
    category: str = WIKIMEDIA_WERELDMUSEUM_CATEGORY,
    *,
    limit: int = 25,
    delay_sec: float = 0.8,
    min_width: int = 500,
    min_height: int = 500,
    session: requests.Session | None = None,
) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    """Ambil kandidat Wayang Golek koleksi Tropenmuseum / Wereldmuseum via Wikimedia Commons.

    Menggunakan `polite_get` dengan jeda sopan dan penanganan `Retry-After` bila
    terkena HTTP 429, serta memfilter lisensi terbuka (CC BY-SA 3.0) dan foto boneka utuh.
    """
    sess = session or build_http_session()
    candidates: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    gcmcontinue: str | None = None
    for _ in range(12):
        params: dict[str, Any] = {
            "action": "query",
            "format": "json",
            "generator": "categorymembers",
            "gcmtitle": category,
            "gcmtype": "file",
            "gcmlimit": 50,
            "prop": "imageinfo",
            "iiprop": "url|size|mime|extmetadata",
        }
        if gcmcontinue:
            params["gcmcontinue"] = gcmcontinue

        resp = polite_get(sess, WIKIMEDIA_API_URL, params=params, delay_sec=delay_sec)
        resp.raise_for_status()
        data = resp.json()
        pages = data.get("query", {}).get("pages", {})

        for page in pages.values():
            raw_title = (page.get("title") or "").strip()
            ii_list = page.get("imageinfo") or []
            if not ii_list:
                continue
            ii = ii_list[0]
            mime = (ii.get("mime") or "").lower()
            if mime not in {"image/jpeg", "image/png", "image/webp"}:
                continue

            width = int(ii.get("width") or 0)
            height = int(ii.get("height") or 0)
            extmeta = ii.get("extmetadata") or {}
            lic_short = (extmeta.get("LicenseShortName") or {}).get("value") or ""
            usage_terms = (extmeta.get("UsageTerms") or {}).get("value") or ""
            raw_desc = (extmeta.get("ImageDescription") or {}).get("value") or ""
            clean_url = clean_wikimedia_url(ii.get("url") or "")

            ok_lic, lic_reason = is_open_license(f"{lic_short} {usage_terms}".strip())
            if not ok_lic:
                rejected.append(
                    {
                        "source_record_id": str(page.get("pageid")),
                        "partner": SOURCE_TROPENMUSEUM,
                        "title": raw_title,
                        "license_raw": lic_short or usage_terms or "N/A",
                        "reason": lic_reason,
                    }
                )
                continue

            title_low = raw_title.lower()
            if any(bad in title_low for bad in EXCLUDED_PART_KEYWORDS):
                rejected.append(
                    {
                        "source_record_id": str(page.get("pageid")),
                        "partner": SOURCE_TROPENMUSEUM,
                        "title": raw_title,
                        "license_raw": lic_short,
                        "reason": "rejected: bagian terpisah / non-boneka utuh",
                    }
                )
                continue

            if width < min_width or height < min_height or not clean_url:
                continue

            candidates.append(
                {
                    "raw_title": raw_title,
                    "raw_desc": raw_desc,
                    "license": lic_short.strip() or "CC BY-SA 3.0",
                    "url": clean_url,
                    "width": width,
                    "height": height,
                }
            )

        gcmcontinue = (data.get("continue") or {}).get("gcmcontinue")
        if not gcmcontinue:
            break

    # Urutkan kandidat agar mendapatkan variasi tokoh ikonik yang kaya dan unik
    candidates.sort(key=_tropenmuseum_priority_score)

    accepted: list[dict[str, str]] = []
    seen_characters: set[str] = set()
    deferred: list[dict[str, Any]] = []

    for cand in candidates:
        char_hint = extract_character_hint(cand["raw_title"], cand["raw_desc"])
        char_key = char_hint.lower()
        clean_title = re.sub(r"^File:", "", cand["raw_title"], flags=re.IGNORECASE)
        clean_title = re.sub(r"\.(jpg|jpeg|png)$", "", clean_title, flags=re.IGNORECASE)

        entry = {
            "id": "",
            "title": clean_title,
            "source": SOURCE_TROPENMUSEUM,
            "license": cand["license"],
            "url": cand["url"],
            "character_hint": char_hint,
        }

        if char_key not in seen_characters and "anonim" not in char_key:
            seen_characters.add(char_key)
            accepted.append(entry)
        else:
            deferred.append(entry)

        if len(accepted) >= limit:
            break

    for entry in deferred:
        if len(accepted) >= limit:
            break
        accepted.append(entry)

    for idx, entry in enumerate(accepted, start=1):
        entry["id"] = f"tropenmuseum_{idx:03d}"

    return accepted, rejected


# ---------------------------------------------------------------------------
# Validasi Gambar Studio Berwarna (Chroma p90) & Metrik Kualitas
# ---------------------------------------------------------------------------


def compute_chroma_p90(img: Image.Image) -> float:
    """Hitung persentil ke-90 chroma per piksel (`max(R,G,B) - min(R,G,B)`).

    Menggunakan persentil ke-90 (bukan rata-rata) agar foto studio Wayang Golek
    berlatar putih/abu-abu netral tetap lolos, sementara foto arsip hitam-putih
    atau grayscale ditolak otomatis (`p90 < 10.0`).
    """
    rgb = img.convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32)
    chroma = arr.max(axis=2) - arr.min(axis=2)
    return float(np.percentile(chroma, 90))


def is_color_studio_image(
    img: Image.Image,
    *,
    min_chroma_p90: float = 10.0,
    min_side: int = 180,
    min_long_side: int = 360,
) -> tuple[bool, str, dict[str, float]]:
    """Evaluasi apakah gambar merupakan foto studio berwarna yang layak untuk training LoRA."""
    width, height = img.size
    rgb = img.convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32)

    chroma = arr.max(axis=2) - arr.min(axis=2)
    chroma_p90 = float(np.percentile(chroma, 90))
    chroma_mean = float(chroma.mean())

    hsv = np.asarray(rgb.convert("HSV"), dtype=np.float32)
    saturation_p90 = float(np.percentile(hsv[:, :, 1], 90))
    brightness_mean = float(hsv[:, :, 2].mean())

    # Kecerahan tepi gambar (indikator latar studio bersih/terang)
    border = max(4, min(width, height) // 20)
    top = arr[:border, :, :].mean()
    bottom = arr[-border:, :, :].mean()
    left = arr[:, :border, :].mean()
    right = arr[:, -border:, :].mean()
    border_brightness = float((top + bottom + left + right) / 4.0)

    metrics = {
        "width": float(width),
        "height": float(height),
        "aspect_ratio": round(width / max(height, 1), 4),
        "chroma_p90": round(chroma_p90, 2),
        "chroma_mean": round(chroma_mean, 2),
        "saturation_p90": round(saturation_p90, 2),
        "brightness_mean": round(brightness_mean, 2),
        "border_brightness": round(border_brightness, 2),
    }

    if min(width, height) < min_side or max(width, height) < min_long_side:
        return (
            False,
            f"resolusi terlalu kecil ({width}x{height}; butuh min_side>={min_side} & min_long_side>={min_long_side})",
            metrics,
        )

    if chroma_p90 < min_chroma_p90:
        return (
            False,
            f"terdeteksi hitam-putih / grayscale (chroma_p90={chroma_p90:.2f} < {min_chroma_p90})",
            metrics,
        )

    return True, "ok", metrics


def analyze_image_properties(img_path: Path, min_chroma_p90: float = 10.0) -> dict[str, Any]:
    """Analisis properti teknis satu file gambar lokal untuk kebutuhan EDA."""
    raw_bytes = img_path.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    file_size_kb = round(len(raw_bytes) / 1024.0, 2)

    with Image.open(io.BytesIO(raw_bytes)) as img:
        img = ImageOps.exif_transpose(img)
        orig_mode = img.mode
        ok_color, status_reason, metrics = is_color_studio_image(
            img, min_chroma_p90=min_chroma_p90
        )

    return {
        "file_path": str(img_path),
        "file_exists": True,
        "file_size_kb": file_size_kb,
        "mode": orig_mode,
        "width": int(metrics["width"]),
        "height": int(metrics["height"]),
        "aspect_ratio": metrics["aspect_ratio"],
        "chroma_p90": metrics["chroma_p90"],
        "chroma_mean": metrics["chroma_mean"],
        "saturation_p90": metrics["saturation_p90"],
        "brightness_mean": metrics["brightness_mean"],
        "border_brightness": metrics["border_brightness"],
        "is_color": ok_color,
        "quality_status": status_reason,
        "sha256": sha256,
    }


# ---------------------------------------------------------------------------
# Simpan / Muat Katalog YAML & Pengunduhan Gambar Mentah
# ---------------------------------------------------------------------------


def validate_catalog_item(item: dict[str, Any]) -> tuple[bool, list[str]]:
    """Validasi struktur skema dan lisensi satu entri katalog YAML."""
    errors: list[str] = []
    for field in REQUIRED_CATALOG_FIELDS:
        val = item.get(field)
        if not isinstance(val, str) or not val.strip():
            errors.append(f"field wajib kosong/tidak valid: {field}")

    url = str(item.get("url") or "")
    if "google.com" in url.lower() or "gstatic.com" in url.lower():
        errors.append("URL berasal dari Google Images (dilarang)")
    if "aucklandmuseum.com" in url.lower() and "/images/medium/" not in url:
        errors.append("URL Auckland Museum harus memakai /images/medium/")

    ok_lic, lic_reason = is_open_license(str(item.get("license") or ""))
    if not ok_lic:
        errors.append(lic_reason)

    return len(errors) == 0, errors


def save_catalog_yaml(
    items: list[dict[str, str]],
    output_path: Path | str,
    *,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Simpan katalog sumber dataset ke `data/metadata/dataset_sources.yaml`."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    clean_items: list[dict[str, str]] = []
    for item in items:
        ok, errs = validate_catalog_item(item)
        if not ok:
            raise ValueError(f"Item katalog tidak valid ({item.get('id')}): {errs}")
        clean_items.append({k: str(item[k]).strip() for k in REQUIRED_CATALOG_FIELDS})

    doc: dict[str, Any] = {
        "metadata": {
            "dataset_name": "wayang-jabar-lora",
            "role": "Peran 1 - Dataset & EDA",
            "description": (
                "Katalog foto studio Wayang Golek berwarna dari koleksi museum "
                "berlisensi terbuka (tanpa Google Images)."
            ),
            "license_policy": (
                "Hanya lisensi museum terbuka (CC BY, Open Share, V&A IIIF Open Access, "
                "CC BY-SA 3.0). Item 'All rights reserved' ditolak otomatis."
            ),
            "total_items": len(clean_items),
            **(metadata or {}),
        },
        "items": clean_items,
    }

    with out.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(
            doc,
            fh,
            sort_keys=False,
            allow_unicode=True,
            width=120,
        )
    return out


def load_catalog_yaml(yaml_path: Path | str) -> list[dict[str, str]]:
    """Muat daftar item katalog dari file `dataset_sources.yaml`."""
    path = Path(yaml_path)
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict) and isinstance(raw.get("items"), list):
        return raw["items"]
    raise ValueError(f"Format YAML katalog tidak dikenali di {path}")


def load_catalog_metadata(yaml_path: Path | str) -> dict[str, Any]:
    """Muat blok metadata header dari file `dataset_sources.yaml`."""
    path = Path(yaml_path)
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if isinstance(raw, dict) and isinstance(raw.get("metadata"), dict):
        return raw["metadata"]
    return {}


def resolve_raw_image_path(raw_dir: Path | str, item_id: str) -> Path:
    """Cari path gambar mentah untuk suatu `item_id` di folder `data/raw/`."""
    base = Path(raw_dir)
    for ext in (".jpg", ".jpeg", ".png", ".webp"):
        cand = base / f"{item_id}{ext}"
        if cand.exists():
            return cand
    return base / f"{item_id}.jpg"


def download_raw_images(
    items: list[dict[str, str]],
    raw_dir: Path | str,
    *,
    overwrite: bool = False,
    wikimedia_delay_sec: float = 2.0,
    default_delay_sec: float = 0.35,
    min_chroma_p90: float = 10.0,
    min_side: int = 180,
    min_long_side: int = 360,
    session: requests.Session | None = None,
) -> dict[str, Any]:
    """Unduh seluruh gambar dari katalog ke `data/raw/` dengan validasi lisensi & warna.

    Returns
    -------
    dict[str, Any]
        Ringkasan hasil unduhan (`downloaded`, `skipped_existing`, `rejected`, `failed`).
    """
    out_dir = Path(raw_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sess = session or build_http_session()

    downloaded: list[dict[str, Any]] = []
    skipped_existing: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()

    for item in items:
        item_id = item["id"]
        url = normalize_auckland_image_url(item["url"])
        ok_lic, lic_reason = is_open_license(item.get("license"))
        if not ok_lic:
            rejected.append({"id": item_id, "url": url, "reason": lic_reason})
            continue

        target_path = out_dir / f"{item_id}.jpg"
        if target_path.exists() and not overwrite:
            props = analyze_image_properties(target_path, min_chroma_p90=min_chroma_p90)
            if props["is_color"] and props["sha256"] not in seen_hashes:
                seen_hashes.add(props["sha256"])
                skipped_existing.append({"id": item_id, "path": str(target_path), **props})
                continue

        is_wiki = "wikimedia.org" in url.lower()
        delay = wikimedia_delay_sec if is_wiki else default_delay_sec

        try:
            resp = polite_get(
                sess,
                url,
                delay_sec=delay,
                max_retries=6 if is_wiki else 4,
                base_backoff=3.0 if is_wiki else 1.5,
                timeout=40,
            )
            if resp.status_code != 200:
                failed.append(
                    {
                        "id": item_id,
                        "url": url,
                        "status_code": resp.status_code,
                        "reason": f"HTTP {resp.status_code}",
                    }
                )
                continue

            raw_bytes = resp.content
            img_hash = hashlib.sha256(raw_bytes).hexdigest()
            if img_hash in seen_hashes:
                rejected.append(
                    {"id": item_id, "url": url, "reason": "duplikat identik (sha256)"}
                )
                continue

            with Image.open(io.BytesIO(raw_bytes)) as img:
                img = ImageOps.exif_transpose(img)
                ok_img, img_reason, metrics = is_color_studio_image(
                    img,
                    min_chroma_p90=min_chroma_p90,
                    min_side=min_side,
                    min_long_side=min_long_side,
                )
                if not ok_img:
                    rejected.append(
                        {"id": item_id, "url": url, "reason": img_reason, **metrics}
                    )
                    continue

                # Simpan bytes asli jika sudah JPEG, atau konversi bersih ke JPEG RGB kualitas tinggi
                fmt = (img.format or "").upper()
                if fmt == "JPEG":
                    target_path.write_bytes(raw_bytes)
                else:
                    img.convert("RGB").save(target_path, format="JPEG", quality=95)

            seen_hashes.add(img_hash)
            downloaded.append(
                {
                    "id": item_id,
                    "path": str(target_path),
                    "sha256": img_hash,
                    "file_size_kb": round(target_path.stat().st_size / 1024.0, 2),
                    **metrics,
                }
            )
        except (requests.RequestException, UnidentifiedImageError, OSError) as exc:
            failed.append({"id": item_id, "url": url, "reason": str(exc)})

    return {
        "downloaded": downloaded,
        "skipped_existing": skipped_existing,
        "rejected": rejected,
        "failed": failed,
    }


def collect_and_download_dataset(
    catalog_path: Path | str = Path("data/metadata/dataset_sources.yaml"),
    raw_dir: Path | str = Path("data/raw"),
    *,
    auckland_target: int = 36,
    va_target: int = 10,
    tropenmuseum_target: int = 22,
    wikimedia_delay_sec: float = 2.0,
    min_chroma_p90: float = 10.0,
    min_side: int = 180,
    min_long_side: int = 360,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Pipeline lengkap Peran 1: kumpulkan kandidat dari 3 museum, unduh, validasi, dan simpan katalog.

    Target bawaan: 36 (Auckland) + 10 (V&A) + 22 (Tropenmuseum) = 68 foto studio berwarna
    (berada tepat di rentang 65-70 foto).
    """
    sess = build_http_session()
    raw_path = Path(raw_dir)
    raw_path.mkdir(parents=True, exist_ok=True)

    # Ambil kandidat dengan buffer kecil agar bila ada gambar yang gagal uji warna/resolusi tetap mencapai target
    auck_cands, auck_rej = fetch_auckland_digitalnz(
        limit=auckland_target + 8, session=sess
    )
    va_cands, va_rej = fetch_va_iiif(limit=va_target + 2, session=sess)
    tm_cands, tm_rej = fetch_wikimedia_tropenmuseum(
        limit=tropenmuseum_target + 8, delay_sec=0.8, session=sess
    )

    all_license_rejected = auck_rej + va_rej + tm_rej
    closed_license_rejected = [
        r for r in all_license_rejected if "lisensi" in r.get("reason", "").lower()
    ]

    final_items: list[dict[str, str]] = []
    download_logs: dict[str, Any] = {"downloaded": [], "skipped_existing": [], "rejected": [], "failed": []}
    seen_hashes: set[str] = set()

    source_plans = [
        ("auckland", auck_cands, auckland_target, 0.35),
        ("va", va_cands, va_target, 0.35),
        ("tropenmuseum", tm_cands, tropenmuseum_target, wikimedia_delay_sec),
    ]

    for prefix, candidates, target_n, delay_s in source_plans:
        accepted_for_source: list[dict[str, str]] = []
        for cand in candidates:
            if len(accepted_for_source) >= target_n:
                break

            next_id = f"{prefix}_{len(accepted_for_source) + 1:03d}"
            probe_item = {**cand, "id": next_id}
            res = download_raw_images(
                [probe_item],
                raw_path,
                overwrite=overwrite,
                wikimedia_delay_sec=delay_s,
                default_delay_sec=delay_s,
                min_chroma_p90=min_chroma_p90,
                min_side=min_side,
                min_long_side=min_long_side,
                session=sess,
            )

            valid_records = res["downloaded"] + res["skipped_existing"]
            if valid_records:
                rec_hash = valid_records[0]["sha256"]
                if rec_hash in seen_hashes:
                    Path(valid_records[0]["path"]).unlink(missing_ok=True)
                    download_logs["rejected"].append(
                        {"id": next_id, "url": probe_item["url"], "reason": "duplikat lintas sumber"}
                    )
                    continue
                seen_hashes.add(rec_hash)
                accepted_for_source.append(probe_item)
                download_logs["downloaded"].extend(res["downloaded"])
                download_logs["skipped_existing"].extend(res["skipped_existing"])
            else:
                download_logs["rejected"].extend(res["rejected"])
                download_logs["failed"].extend(res["failed"])

        final_items.extend(accepted_for_source)

    # Hapus file yatim di data/raw jika ada sisa percobaan sebelumnya yang tidak masuk katalog
    valid_ids = {it["id"] for it in final_items}
    for leftover in raw_path.glob("*.jpg"):
        if leftover.stem not in valid_ids:
            leftover.unlink(missing_ok=True)

    counts_by_source: dict[str, int] = {}
    counts_by_license: dict[str, int] = {}
    for it in final_items:
        counts_by_source[it["source"]] = counts_by_source.get(it["source"], 0) + 1
        counts_by_license[it["license"]] = counts_by_license.get(it["license"], 0) + 1

    saved_catalog = save_catalog_yaml(
        final_items,
        catalog_path,
        metadata={
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "counts_by_source": counts_by_source,
            "counts_by_license": counts_by_license,
            "rejected_closed_license_count": len(closed_license_rejected),
            "rejected_closed_license_examples": [
                {
                    "partner": r.get("partner"),
                    "title": r.get("title"),
                    "license_raw": r.get("license_raw"),
                    "reason": r.get("reason"),
                }
                for r in closed_license_rejected[:10]
            ],
        },
    )

    return {
        "catalog_path": str(saved_catalog),
        "raw_dir": str(raw_path),
        "total_items": len(final_items),
        "counts_by_source": counts_by_source,
        "counts_by_license": counts_by_license,
        "license_rejected": all_license_rejected,
        "closed_license_rejected": closed_license_rejected,
        "download_summary": {
            "downloaded_count": len(download_logs["downloaded"]),
            "skipped_existing_count": len(download_logs["skipped_existing"]),
            "rejected_quality_count": len(download_logs["rejected"]),
            "failed_count": len(download_logs["failed"]),
            "rejected_details": download_logs["rejected"],
            "failed_details": download_logs["failed"],
        },
    }


# ---------------------------------------------------------------------------
# Utilitas EDA & Visualisasi Contact Sheet
# ---------------------------------------------------------------------------


def build_eda_dataframe(
    catalog_path: Path | str = Path("data/metadata/dataset_sources.yaml"),
    raw_dir: Path | str = Path("data/raw"),
    *,
    min_chroma_p90: float = 10.0,
) -> pd.DataFrame:
    """Bangun `pandas.DataFrame` gabungan metadata katalog dan metrik gambar mentah untuk EDA."""
    items = load_catalog_yaml(catalog_path)
    rows: list[dict[str, Any]] = []

    for item in items:
        img_path = resolve_raw_image_path(raw_dir, item["id"])
        row: dict[str, Any] = dict(item)
        ok_lic, lic_reason = is_open_license(item.get("license"))
        row["license_valid"] = ok_lic
        row["license_check_note"] = lic_reason

        if img_path.exists():
            row.update(analyze_image_properties(img_path, min_chroma_p90=min_chroma_p90))
        else:
            row.update(
                {
                    "file_path": str(img_path),
                    "file_exists": False,
                    "file_size_kb": np.nan,
                    "mode": None,
                    "width": np.nan,
                    "height": np.nan,
                    "aspect_ratio": np.nan,
                    "chroma_p90": np.nan,
                    "chroma_mean": np.nan,
                    "saturation_p90": np.nan,
                    "brightness_mean": np.nan,
                    "border_brightness": np.nan,
                    "is_color": False,
                    "quality_status": "file_missing",
                    "sha256": None,
                }
            )
        rows.append(row)

    return pd.DataFrame(rows)


def render_contact_sheet(
    items: Sequence[dict[str, Any]],
    raw_dir: Path | str,
    *,
    output_path: Path | str | None = None,
    cols: int = 8,
    thumb_size: int = 180,
    padding: int = 10,
    label_height: int = 24,
) -> Image.Image:
    """Render grid contact sheet berlabel (`id` + `character_hint`) untuk inspeksi visual."""
    if not items:
        raise ValueError("Daftar item kosong; tidak dapat membuat contact sheet.")

    n = len(items)
    rows = (n + cols - 1) // cols
    cell_w = thumb_size + padding
    cell_h = thumb_size + label_height + padding
    canvas_w = cols * cell_w + padding
    canvas_h = rows * cell_h + padding

    sheet = Image.new("RGB", (canvas_w, canvas_h), color=(245, 245, 245))
    draw = ImageDraw.Draw(sheet)

    for idx, item in enumerate(items):
        r, c = divmod(idx, cols)
        x0 = padding + c * cell_w
        y0 = padding + r * cell_h

        img_path = resolve_raw_image_path(raw_dir, item["id"])
        # Bingkai putih per sel
        draw.rectangle(
            [x0, y0, x0 + thumb_size, y0 + thumb_size + label_height],
            fill=(255, 255, 255),
            outline=(210, 210, 210),
        )
        if img_path.exists():
            with Image.open(img_path) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                im.thumbnail((thumb_size - 4, thumb_size - 4), Image.Resampling.LANCZOS)
                ox = x0 + (thumb_size - im.width) // 2
                oy = y0 + (thumb_size - im.height) // 2
                sheet.paste(im, (ox, oy))

        short_hint = str(item.get("character_hint", ""))[:18]
        label = f"{item['id']} | {short_hint}"
        draw.text((x0 + 4, y0 + thumb_size + 5), label[:28], fill=(30, 30, 30))

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(out, format="JPEG", quality=92)

    return sheet


# ---------------------------------------------------------------------------
# Pembersihan, Deduplikasi, Padding 512x512, Captioning & Analisis Dataset
# ---------------------------------------------------------------------------


def ensure_caption_overrides_template(
    overrides_path: Path | str = DEFAULT_OVERRIDES_PATH,
    *,
    overwrite: bool = False,
) -> Path:
    """Pastikan file `data/metadata/caption_overrides.yaml` tersedia dengan struktur standar."""
    path = Path(overrides_path)
    if path.exists() and not overwrite:
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    template = """# Konfigurasi Exclude Manual & Override Caption (Peran 1 - Dataset & EDA)
# ------------------------------------------------------------------------
# 1. `exclude_ids`: daftar ID dari data/metadata/dataset_sources.yaml yang ingin
#    dikeluarkan secara manual dari data/processed/ dan metadata.jsonl.
#    Contoh:
#      exclude_ids:
#        - auckland_012
#        - va_004
#
# 2. `exclude_reasons`: catatan opsional alasan eksklusi per ID untuk audit.
#
# 3. `caption_overrides`: override teks caption per ID (token pemicu `wynggolek_sunda`
#    akan tetap ditambahkan otomatis di awal jika belum tercantum).

exclude_ids: []

exclude_reasons: {}

caption_overrides:
  auckland_012: >-
    wynggolek_sunda, traditional West Javanese Sundanese wooden rod puppet of a noble female character,
    carved painted pink face in profile, ornate gold headdress and bodice, long pink cloth skirt,
    hand manipulation rods, studio photography on clean light background
  va_001: >-
    wynggolek_sunda, traditional Javanese and West Javanese wooden rod puppet of a noble warrior,
    carved painted red face with black mustache, gold and black crown, gold painted torso,
    traditional checkered batik kain sarong, bamboo hand rods, studio photography on clean light background
  va_002: >-
    wynggolek_sunda, traditional Javanese and West Javanese wooden rod puppet of a refined female noble,
    carved painted white face, dark velvet blouse and ornate red-orange batik kain sarong,
    bamboo hand rods, studio photography on clean light background
  va_003: >-
    wynggolek_sunda, traditional Javanese and West Javanese wooden rod puppet of a refined male noble,
    carved painted white face, ornate gold and red headdress, brown-gold traditional batik kain sarong,
    bamboo hand rods, studio photography on clean light background
  va_004: >-
    wynggolek_sunda, traditional Javanese and West Javanese wooden rod puppet of an expressive fierce character,
    carved painted red face with black hair and open mouth, checkered cloth tunic,
    bamboo hand rods, studio photography on clean light background
"""
    path.write_text(template, encoding="utf-8")
    return path


def load_caption_overrides(
    overrides_path: Path | str | None = DEFAULT_OVERRIDES_PATH,
) -> dict[str, Any]:
    """Muat daftar exclude manual dan override caption dari `caption_overrides.yaml`."""
    if overrides_path is None:
        return {"exclude_ids": set(), "exclude_reasons": {}, "caption_overrides": {}}

    path = Path(overrides_path)
    if not path.exists():
        return {"exclude_ids": set(), "exclude_reasons": {}, "caption_overrides": {}}

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Format {path} harus berupa mapping YAML.")

    raw_excludes = raw.get("exclude_ids")
    if raw_excludes is None:
        raw_excludes = raw.get("exclude") or []

    exclude_ids: set[str] = set()
    exclude_reasons: dict[str, str] = {}
    if isinstance(raw_excludes, list):
        for entry in raw_excludes:
            if isinstance(entry, dict) and entry.get("id"):
                eid = str(entry["id"]).strip()
                exclude_ids.add(eid)
                if entry.get("reason"):
                    exclude_reasons[eid] = str(entry["reason"]).strip()
            elif entry:
                exclude_ids.add(str(entry).strip())
    elif isinstance(raw_excludes, dict):
        for k, v in raw_excludes.items():
            eid = str(k).strip()
            exclude_ids.add(eid)
            if v:
                exclude_reasons[eid] = str(v).strip()

    extra_reasons = raw.get("exclude_reasons") or {}
    if isinstance(extra_reasons, dict):
        for k, v in extra_reasons.items():
            if k and v:
                exclude_reasons[str(k).strip()] = str(v).strip()

    raw_overrides = raw.get("caption_overrides")
    if raw_overrides is None:
        raw_overrides = raw.get("overrides") or {}
    caption_overrides: dict[str, str] = {}
    if isinstance(raw_overrides, dict):
        for k, v in raw_overrides.items():
            if k and isinstance(v, str) and v.strip():
                caption_overrides[str(k).strip()] = re.sub(r"\s+", " ", v).strip()

    return {
        "exclude_ids": exclude_ids,
        "exclude_reasons": exclude_reasons,
        "caption_overrides": caption_overrides,
    }


def classify_character_archetype(character_hint: str) -> str:
    """Kelompokkan `character_hint` ke arketipe tokoh Wayang Golek untuk analisis EDA & captioning."""
    low = (character_hint or "").lower()

    if any(
        kw in low
        for kw in ("cepot", "semar", "gareng", "petruk", "bagong", "togog", "mbelung", "pak haji", "punakawan", "clown")
    ):
        return "Punakawan"
    if any(
        kw in low
        for kw in ("srikandi", "shinta", "sinta", "subadra", "drupadi", "banowati", "pregiwa", "sarpa kenaka", "putri", "perempuan")
    ):
        return "Putri / Dewi"
    if any(kw in low for kw in ("hanoman", "hanuman", "sugriwa", "subali", "anggada", "anila")):
        return "Wanara (Kera)"
    if any(
        kw in low
        for kw in (
            "rahwana",
            "dasamuka",
            "kumbakarna",
            "indrajit",
            "indrajid",
            "dursasana",
            "duryodhana",
            "suyodhana",
            "sengkuni",
            "burisrawa",
            "kangsadewa",
            "aswatama",
            "kartamarma",
            "gandamana",
            "durga",
            "buta",
            "cakil",
            "gagah",
        )
    ):
        return "Raksasa / Antagonis"
    if any(kw in low for kw in ("batara", "betara", "ganesha", "durna", "bisma")):
        return "Dewa / Resi"
    if any(
        kw in low
        for kw in (
            "arjuna",
            "bima",
            "gatotkaca",
            "abimanyu",
            "antareja",
            "nakula",
            "sadewa",
            "puntadewa",
            "darmakusuma",
            "kresna",
            "rama",
            "wibisana",
            "salya",
            "sentanu",
            "baladewa",
            "pancatnyana",
            "tirtanata",
            "sugali",
            "jagal abilawa",
            "jembowati",
            "prabandala",
            "padas gempal",
            "patih",
            "halus",
        )
    ):
        return "Ksatria / Pandawa"
    return "Tokoh Wayang Golek Umum"


def build_wayang_caption(
    item: dict[str, str],
    *,
    trigger_token: str = TRIGGER_TOKEN,
    override_caption: str | None = None,
) -> str:
    """Bangun caption pelatihan SD v1.5 LoRA dengan trigger token `wynggolek_sunda`."""
    if override_caption and override_caption.strip():
        text = re.sub(r"\s+", " ", override_caption).strip()
        if trigger_token.lower() not in text.lower():
            text = f"{trigger_token}, {text}"
        return text

    char_hint = (item.get("character_hint") or "Tokoh Wayang Golek").strip()
    archetype = classify_character_archetype(char_hint)
    is_generic = char_hint.lower().startswith("tokoh wayang golek")

    archetype_traits = {
        "Punakawan": (
            "expressive carved painted wooden face, traditional Sundanese punakawan attire "
            "and batik kain sarong"
        ),
        "Putri / Dewi": (
            "serene carved painted wooden face, ornate gold headdress, embroidered velvet "
            "bodice and traditional batik kain sarong"
        ),
        "Wanara (Kera)": (
            "carved painted monkey warrior wooden face, ornate traditional crown, "
            "beaded chest ornament and batik kain sarong"
        ),
        "Raksasa / Antagonis": (
            "bold fierce carved painted wooden face, ornate traditional makuta crown, "
            "embroidered chestpiece and batik kain sarong"
        ),
        "Dewa / Resi": (
            "carved painted deity wooden face, intricate gold makuta crown, "
            "ornamental velvet kace chestpiece and batik kain sarong"
        ),
        "Ksatria / Pandawa": (
            "refined carved painted wooden face, ornate gold Sundanese makuta crown, "
            "beaded velvet kace chestpiece and traditional batik kain sarong"
        ),
        "Tokoh Wayang Golek Umum": (
            "intricately carved painted wooden face, ornate traditional headdress "
            "and batik kain sarong"
        ),
    }

    subject_phrase = (
        "traditional West Javanese Sundanese wooden rod puppet"
        if is_generic
        else f"traditional West Javanese Sundanese wooden rod puppet of {char_hint}"
    )
    traits = archetype_traits.get(archetype, archetype_traits["Tokoh Wayang Golek Umum"])

    return (
        f"{trigger_token}, {subject_phrase}, {traits}, "
        "studio photography on clean neutral light background"
    )


def estimate_background_color(
    img: Image.Image,
    *,
    border_ratio: float = 0.05,
) -> tuple[int, int, int]:
    """Estimasi warna latar studio dari piksel tepi sisi yang akan diberi padding.

    Untuk gambar potret (`width < height`), padding ditambahkan di sisi kiri dan kanan
    sehingga median piksel tepi kiri/kanan dipakai agar transisi padding menyatu halus.
    Untuk gambar lanskap (`width > height`), median tepi atas/bawah dipakai.
    """
    rgb = img.convert("RGB")
    arr = np.asarray(rgb, dtype=np.uint8)
    h, w, _ = arr.shape
    bw = max(4, int(round(w * border_ratio)))
    bh = max(4, int(round(h * border_ratio)))

    if w < h:
        # Potret: ambil tepi kiri & kanan (bagian atas-tengah agar bebas bayangan dudukan bawah)
        y_end = max(bh + 1, int(h * 0.85))
        left_strip = arr[:y_end, :bw, :].reshape(-1, 3)
        right_strip = arr[:y_end, -bw:, :].reshape(-1, 3)
        samples = np.concatenate([left_strip, right_strip], axis=0)
    elif w > h:
        top_strip = arr[:bh, :, :].reshape(-1, 3)
        bottom_strip = arr[-bh:, :, :].reshape(-1, 3)
        samples = np.concatenate([top_strip, bottom_strip], axis=0)
    else:
        top_strip = arr[:bh, :, :].reshape(-1, 3)
        bottom_strip = arr[-bh:, :, :].reshape(-1, 3)
        left_strip = arr[:, :bw, :].reshape(-1, 3)
        right_strip = arr[:, -bw:, :].reshape(-1, 3)
        samples = np.concatenate([top_strip, bottom_strip, left_strip, right_strip], axis=0)

    med = np.median(samples, axis=0)
    return (int(round(med[0])), int(round(med[1])), int(round(med[2])))


def pad_and_resize_square(
    img: Image.Image,
    *,
    target_size: int = TARGET_IMAGE_SIZE,
    pad_color: tuple[int, int, int] | None = None,
) -> tuple[Image.Image, dict[str, Any]]:
    """Ubah ukuran gambar ke `target_size x target_size` TANPA cropping dengan padding warna latar.

    Rasio aspek asli dipertahankan sepenuhnya sehingga mahkota (`makuta`/`gelung`),
    tongkat tangan (`tuding`), dan kain batik bawah tidak pernah terpotong.
    """
    rgb = img.convert("RGB")
    orig_w, orig_h = rgb.size
    bg_color = pad_color if pad_color is not None else estimate_background_color(rgb)

    scale = target_size / float(max(orig_w, orig_h))
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))
    # Pastikan tidak melampaui target_size akibat pembulatan
    new_w = min(new_w, target_size)
    new_h = min(new_h, target_size)

    resized = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (target_size, target_size), color=bg_color)

    pad_left = (target_size - new_w) // 2
    pad_top = (target_size - new_h) // 2
    pad_right = target_size - new_w - pad_left
    pad_bottom = target_size - new_h - pad_top
    canvas.paste(resized, (pad_left, pad_top))

    pad_info = {
        "orig_width": orig_w,
        "orig_height": orig_h,
        "scaled_width": new_w,
        "scaled_height": new_h,
        "pad_left": pad_left,
        "pad_right": pad_right,
        "pad_top": pad_top,
        "pad_bottom": pad_bottom,
        "pad_color_rgb": list(bg_color),
        "padding_applied": bool(pad_left or pad_right or pad_top or pad_bottom),
    }
    return canvas, pad_info


def compute_rgb_fingerprint(img: Image.Image, size: int = 32) -> np.ndarray:
    """Hitung sidik jari RGB 32x32 untuk deteksi near-duplicate tanpa false-positive siluet studio."""
    small = img.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    return np.asarray(small, dtype=np.float32)


def find_near_duplicate(
    fingerprint: np.ndarray,
    existing_fingerprints: Sequence[tuple[str, np.ndarray]],
    *,
    mae_threshold: float = 4.5,
) -> tuple[str | None, float]:
    """Cari gambar near-duplicate berdasarkan Mean Absolute Error (MAE) RGB 32x32."""
    best_id: str | None = None
    best_mae = float("inf")
    for other_id, other_fp in existing_fingerprints:
        mae = float(np.abs(fingerprint - other_fp).mean())
        if mae < best_mae:
            best_mae = mae
            best_id = other_id
    if best_id is not None and best_mae < mae_threshold:
        return best_id, round(best_mae, 3)
    return None, round(best_mae, 3) if best_id is not None else float("inf")


def validate_raw_image_file(
    img_path: Path,
    *,
    min_chroma_p90: float = 10.0,
    min_side: int = 180,
    min_long_side: int = 360,
) -> tuple[bool, str, Image.Image | None, dict[str, Any]]:
    """Periksa satu file gambar mentah: eksistensi, integritas/korup, ukuran minimum, dan warna."""
    if not img_path.exists():
        return False, "missing", None, {"detail": f"file tidak ditemukan: {img_path}"}

    try:
        raw_bytes = img_path.read_bytes()
        if len(raw_bytes) < 512:
            return False, "corrupt", None, {"detail": f"ukuran file tidak wajar ({len(raw_bytes)} bytes)"}

        # Langkah 1: verifikasi integritas struktur file gambar
        with Image.open(io.BytesIO(raw_bytes)) as verifier:
            verifier.verify()

        # Langkah 2: decode penuh piksel & terapkan orientasi EXIF
        with Image.open(io.BytesIO(raw_bytes)) as opened:
            opened.load()
            img = ImageOps.exif_transpose(opened).convert("RGB")
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        return False, "corrupt", None, {"detail": f"file korup / tidak terbaca: {exc}"}

    raw_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    pixel_sha256 = hashlib.sha256(img.tobytes()).hexdigest()
    ok_color, reason, metrics = is_color_studio_image(
        img,
        min_chroma_p90=min_chroma_p90,
        min_side=min_side,
        min_long_side=min_long_side,
    )
    metrics["raw_sha256"] = raw_sha256
    metrics["pixel_sha256"] = pixel_sha256
    metrics["raw_file_size_kb"] = round(len(raw_bytes) / 1024.0, 2)

    if not ok_color:
        if "resolusi terlalu kecil" in reason:
            return False, "too_small", None, {"detail": reason, **metrics}
        if "hitam-putih" in reason:
            return False, "grayscale", None, {"detail": reason, **metrics}
        return False, "quality_rejected", None, {"detail": reason, **metrics}

    return True, "ok", img, metrics


def load_metadata_jsonl(
    metadata_jsonl_path: Path | str = DEFAULT_METADATA_JSONL_PATH,
) -> list[dict[str, Any]]:
    """Muat seluruh entri dari `data/processed/metadata.jsonl` format Hugging Face."""
    path = Path(metadata_jsonl_path)
    entries: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


def _numeric_summary(series: Sequence[float]) -> dict[str, float]:
    """Hitung statistik deskriptif ringkas untuk ekspor JSON."""
    arr = np.asarray(list(series), dtype=np.float64)
    if arr.size == 0:
        return {"min": 0.0, "median": 0.0, "mean": 0.0, "max": 0.0}
    return {
        "min": round(float(np.min(arr)), 2),
        "median": round(float(np.median(arr)), 2),
        "mean": round(float(np.mean(arr)), 2),
        "max": round(float(np.max(arr)), 2),
    }


def clean_and_preprocess_dataset(
    catalog_path: Path | str = DEFAULT_CATALOG_PATH,
    raw_dir: Path | str = DEFAULT_RAW_DIR,
    processed_dir: Path | str = DEFAULT_PROCESSED_DIR,
    metadata_jsonl_path: Path | str = DEFAULT_METADATA_JSONL_PATH,
    overrides_path: Path | str = DEFAULT_OVERRIDES_PATH,
    analysis_json_path: Path | str = DEFAULT_ANALYSIS_PATH,
    *,
    target_size: int = TARGET_IMAGE_SIZE,
    trigger_token: str = TRIGGER_TOKEN,
    output_format: str = "png",
    min_chroma_p90: float = 10.0,
    min_side: int = 180,
    min_long_side: int = 360,
    near_dup_mae_threshold: float = 4.5,
    clean_stale_outputs: bool = True,
) -> dict[str, Any]:
    """Bersihkan `data/raw/`, pad+resize 512x512 tanpa crop, dan hasilkan artefak training.

    Tahapan pembersihan:
    1. Exclude manual berdasarkan `data/metadata/caption_overrides.yaml`.
    2. Validasi lisensi terbuka (pertahanan berlapis).
    3. Cek file korup/rusak dan cek ukuran minimum (`min_side`, `min_long_side`).
    4. Buang foto hitam-putih / grayscale (`chroma_p90 < min_chroma_p90`).
    5. Hapus duplikat identik (`raw_sha256` & `pixel_sha256`) dan near-duplicate RGB 32x32.
    6. Ubah ukuran ke `512x512` tanpa cropping menggunakan padding warna latar studio.
    7. Simpan gambar ke `data/processed/`, `data/processed/metadata.jsonl` (format Hugging Face
       dengan trigger token `wynggolek_sunda`), dan `data/metadata/dataset_analysis.json`.
    """
    cat_path = Path(catalog_path)
    raw_path = Path(raw_dir)
    proc_path = Path(processed_dir)
    jsonl_path = Path(metadata_jsonl_path)
    ovr_path = Path(overrides_path)
    analysis_path = Path(analysis_json_path)

    proc_path.mkdir(parents=True, exist_ok=True)
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    analysis_path.parent.mkdir(parents=True, exist_ok=True)

    ensure_caption_overrides_template(ovr_path)
    overrides = load_caption_overrides(ovr_path)
    exclude_ids: set[str] = overrides["exclude_ids"]
    exclude_reasons: dict[str, str] = overrides["exclude_reasons"]
    caption_overrides: dict[str, str] = overrides["caption_overrides"]

    catalog_meta = load_catalog_metadata(cat_path)
    catalog_items = load_catalog_yaml(cat_path)

    ext = output_format.lower().lstrip(".")
    if ext not in {"png", "jpg", "jpeg"}:
        raise ValueError(f"Format output tidak didukung: {output_format!r}")

    processed_records: list[dict[str, Any]] = []
    metadata_entries: list[dict[str, str]] = []
    excluded_manual: list[dict[str, Any]] = []
    rejected_items: list[dict[str, Any]] = []

    seen_raw_hashes: dict[str, str] = {}
    seen_pixel_hashes: dict[str, str] = {}
    seen_fingerprints: list[tuple[str, np.ndarray]] = []
    rejection_counts = {
        "corrupt": 0,
        "missing": 0,
        "too_small": 0,
        "grayscale": 0,
        "duplicate": 0,
        "closed_license": 0,
    }

    for item in catalog_items:
        item_id = item["id"]

        # 1. Exclude manual dari caption_overrides.yaml
        if item_id in exclude_ids:
            excluded_manual.append(
                {
                    "id": item_id,
                    "character_hint": item.get("character_hint"),
                    "source": item.get("source"),
                    "reason": exclude_reasons.get(item_id, "manual exclude via caption_overrides.yaml"),
                }
            )
            continue

        # 2. Validasi lisensi terbuka
        ok_lic, lic_reason = is_open_license(item.get("license"))
        if not ok_lic:
            rejection_counts["closed_license"] += 1
            rejected_items.append({"id": item_id, "category": "closed_license", "detail": lic_reason})
            continue

        # 3 & 4. Cek korup, ukuran minimum, dan filter hitam-putih
        img_path = resolve_raw_image_path(raw_path, item_id)
        ok_img, status, decoded_img, metrics = validate_raw_image_file(
            img_path,
            min_chroma_p90=min_chroma_p90,
            min_side=min_side,
            min_long_side=min_long_side,
        )
        if not ok_img or decoded_img is None:
            cat_key = status if status in rejection_counts else "corrupt"
            rejection_counts[cat_key] += 1
            rejected_items.append(
                {"id": item_id, "category": cat_key, "detail": metrics.get("detail", status)}
            )
            continue

        # 5. Deduplikasi exact (raw_sha256 & pixel_sha256) + perceptual near-duplicate
        raw_sha = metrics["raw_sha256"]
        pix_sha = metrics["pixel_sha256"]
        if raw_sha in seen_raw_hashes:
            rejection_counts["duplicate"] += 1
            rejected_items.append(
                {
                    "id": item_id,
                    "category": "duplicate",
                    "detail": f"duplikat byte identik dengan {seen_raw_hashes[raw_sha]}",
                }
            )
            continue
        if pix_sha in seen_pixel_hashes:
            rejection_counts["duplicate"] += 1
            rejected_items.append(
                {
                    "id": item_id,
                    "category": "duplicate",
                    "detail": f"duplikat piksel identik dengan {seen_pixel_hashes[pix_sha]}",
                }
            )
            continue

        fp = compute_rgb_fingerprint(decoded_img)
        near_id, near_mae = find_near_duplicate(
            fp, seen_fingerprints, mae_threshold=near_dup_mae_threshold
        )
        if near_id is not None:
            rejection_counts["duplicate"] += 1
            rejected_items.append(
                {
                    "id": item_id,
                    "category": "duplicate",
                    "detail": f"near-duplicate dengan {near_id} (RGB32 MAE={near_mae})",
                }
            )
            continue

        seen_raw_hashes[raw_sha] = item_id
        seen_pixel_hashes[pix_sha] = item_id
        seen_fingerprints.append((item_id, fp))

        # 6. Pad + resize 512x512 tanpa cropping
        square_img, pad_info = pad_and_resize_square(decoded_img, target_size=target_size)
        file_name = f"{item_id}.{ext}"
        out_img_path = proc_path / file_name
        if ext == "png":
            square_img.save(out_img_path, format="PNG", optimize=True)
        else:
            square_img.save(out_img_path, format="JPEG", quality=95)

        proc_bytes = out_img_path.read_bytes()
        proc_sha256 = hashlib.sha256(proc_bytes).hexdigest()
        proc_size_kb = round(len(proc_bytes) / 1024.0, 2)
        proc_chroma_p90 = round(compute_chroma_p90(square_img), 2)

        # 7. Bangun caption dengan trigger token wynggolek_sunda
        override_text = caption_overrides.get(item_id)
        caption_text = build_wayang_caption(
            item, trigger_token=trigger_token, override_caption=override_text
        )
        archetype = classify_character_archetype(item.get("character_hint", ""))

        metadata_entries.append({"file_name": file_name, "text": caption_text})
        processed_records.append(
            {
                "id": item_id,
                "file_name": file_name,
                "processed_path": str(out_img_path),
                "raw_path": str(img_path),
                "title": item["title"],
                "source": item["source"],
                "license": item["license"],
                "character_hint": item["character_hint"],
                "archetype": archetype,
                "caption": caption_text,
                "caption_overridden": bool(override_text),
                "caption_word_count": len(caption_text.split()),
                "orig_width": pad_info["orig_width"],
                "orig_height": pad_info["orig_height"],
                "orig_aspect_ratio": metrics["aspect_ratio"],
                "processed_width": target_size,
                "processed_height": target_size,
                "scaled_width": pad_info["scaled_width"],
                "scaled_height": pad_info["scaled_height"],
                "pad_left": pad_info["pad_left"],
                "pad_right": pad_info["pad_right"],
                "pad_top": pad_info["pad_top"],
                "pad_bottom": pad_info["pad_bottom"],
                "pad_color_rgb": pad_info["pad_color_rgb"],
                "padding_applied": pad_info["padding_applied"],
                "chroma_p90": metrics["chroma_p90"],
                "chroma_mean": metrics["chroma_mean"],
                "processed_chroma_p90": proc_chroma_p90,
                "border_brightness": metrics["border_brightness"],
                "raw_file_size_kb": metrics["raw_file_size_kb"],
                "processed_file_size_kb": proc_size_kb,
                "raw_sha256": raw_sha,
                "processed_sha256": proc_sha256,
            }
        )

    # Hapus gambar lama di data/processed/ yang tidak ada di hasil terbaru (mis. baru di-exclude)
    if clean_stale_outputs:
        valid_files = {entry["file_name"] for entry in metadata_entries}
        for stale in proc_path.iterdir():
            if stale.is_file() and stale.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
                if stale.name not in valid_files:
                    stale.unlink(missing_ok=True)

    # Simpan data/processed/metadata.jsonl format Hugging Face imagefolder
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for entry in metadata_entries:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    # Susun statistik lengkap untuk data/metadata/dataset_analysis.json
    by_source: dict[str, int] = {}
    by_license: dict[str, int] = {}
    by_archetype: dict[str, int] = {}
    for rec in processed_records:
        by_source[rec["source"]] = by_source.get(rec["source"], 0) + 1
        by_license[rec["license"]] = by_license.get(rec["license"], 0) + 1
        by_archetype[rec["archetype"]] = by_archetype.get(rec["archetype"], 0) + 1

    trigger_hits = sum(
        1 for e in metadata_entries if trigger_token.lower() in e["text"].lower()
    )
    def _portable(p: Path) -> str:
        try:
            return p.resolve().relative_to(Path.cwd().resolve()).as_posix()
        except ValueError:
            # Jika dipanggil dari subfolder (mis. notebooks/), coba relatif terhadap parent
            try:
                return p.resolve().relative_to(Path.cwd().resolve().parent).as_posix()
            except ValueError:
                return p.as_posix()

    analysis: dict[str, Any] = {
        "dataset_name": "wayang-jabar-lora",
        "role": "Peran 1 - Dataset, Preprocessing & EDA",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "preprocessing_config": {
            "trigger_token": trigger_token,
            "target_resolution": target_size,
            "output_format": ext,
            "resize_strategy": "aspect_ratio_preserving_background_padding_lanczos_no_crop",
            "min_chroma_p90": min_chroma_p90,
            "min_side": min_side,
            "min_long_side": min_long_side,
            "near_dup_mae_threshold": near_dup_mae_threshold,
        },
        "counts": {
            "catalog_total": len(catalog_items),
            "processed_total": len(processed_records),
            "excluded_manual": len(excluded_manual),
            "rejected_corrupt": rejection_counts["corrupt"],
            "rejected_missing": rejection_counts["missing"],
            "rejected_too_small": rejection_counts["too_small"],
            "rejected_grayscale": rejection_counts["grayscale"],
            "rejected_duplicate": rejection_counts["duplicate"],
            "rejected_closed_license_preprocessing": rejection_counts["closed_license"],
            "rejected_closed_license_sourcing": int(
                catalog_meta.get("rejected_closed_license_count", 0)
            ),
            "padding_applied_count": sum(1 for r in processed_records if r["padding_applied"]),
            "caption_override_count": sum(1 for r in processed_records if r["caption_overridden"]),
            "unique_processed_sha256": len({r["processed_sha256"] for r in processed_records}),
        },
        "distributions": {
            "by_source": by_source,
            "by_license": by_license,
            "by_archetype": by_archetype,
        },
        "raw_image_stats": {
            "width_px": _numeric_summary([r["orig_width"] for r in processed_records]),
            "height_px": _numeric_summary([r["orig_height"] for r in processed_records]),
            "aspect_ratio": _numeric_summary([r["orig_aspect_ratio"] for r in processed_records]),
            "chroma_p90": _numeric_summary([r["chroma_p90"] for r in processed_records]),
            "chroma_mean": _numeric_summary([r["chroma_mean"] for r in processed_records]),
            "border_brightness": _numeric_summary(
                [r["border_brightness"] for r in processed_records]
            ),
            "file_size_kb": _numeric_summary([r["raw_file_size_kb"] for r in processed_records]),
        },
        "processed_image_stats": {
            "resolution": f"{target_size}x{target_size}",
            "all_exact_target_size": all(
                r["processed_width"] == target_size and r["processed_height"] == target_size
                for r in processed_records
            ),
            "chroma_p90": _numeric_summary([r["processed_chroma_p90"] for r in processed_records]),
            "file_size_kb": _numeric_summary(
                [r["processed_file_size_kb"] for r in processed_records]
            ),
            "total_disk_mb": round(
                sum(r["processed_file_size_kb"] for r in processed_records) / 1024.0, 2
            ),
        },
        "caption_stats": {
            "total_captions": len(metadata_entries),
            "trigger_token": trigger_token,
            "trigger_token_coverage": round(
                trigger_hits / max(len(metadata_entries), 1), 4
            ),
            "word_count": _numeric_summary([r["caption_word_count"] for r in processed_records]),
            "unique_character_hints": len({r["character_hint"] for r in processed_records}),
        },
        "artifacts": {
            "catalog_yaml": _portable(cat_path),
            "caption_overrides_yaml": _portable(ovr_path),
            "processed_dir": _portable(proc_path),
            "metadata_jsonl": _portable(jsonl_path),
            "analysis_json": _portable(analysis_path),
            "eda_plot": DEFAULT_EDA_PLOT_PATH.as_posix(),
            "preview_grid": DEFAULT_PREVIEW_GRID_PATH.as_posix(),
        },
        "excluded_manual_items": excluded_manual,
        "rejected_items": rejected_items,
    }

    analysis_path.write_text(
        json.dumps(analysis, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    return {
        "analysis": analysis,
        "records": processed_records,
        "metadata_entries": metadata_entries,
    }


def plot_dataset_eda(
    df_processed: pd.DataFrame,
    analysis: dict[str, Any] | None = None,
    *,
    output_path: Path | str | None = DEFAULT_EDA_PLOT_PATH,
) -> plt.Figure:
    """Bangun dan simpan grafik ringkasan EDA dataset (`outputs/plots/dataset_eda.png`)."""
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.8), dpi=150)

    short_source_labels = {
        SOURCE_AUCKLAND: "Auckland Museum\n(DigitalNZ)",
        SOURCE_VA: "V&A London\n(IIIF)",
        SOURCE_TROPENMUSEUM: "Tropenmuseum\n(Wikimedia)",
    }
    palette = {
        SOURCE_AUCKLAND: ("Auckland Museum", "#2A6F97", "o"),
        SOURCE_VA: ("V&A London", "#C85A32", "s"),
        SOURCE_TROPENMUSEUM: ("Tropenmuseum", "#4C956C", "^"),
    }

    # 1. Distribusi Sumber Museum
    ax = axes[0, 0]
    src_counts = df_processed["source"].value_counts()
    labels = [short_source_labels.get(s, s) for s in src_counts.index]
    bar_colors = [palette.get(s, ("", "#555555", "o"))[1] for s in src_counts.index]
    bars = ax.bar(labels, src_counts.values, width=0.58, color=bar_colors, edgecolor="#222", linewidth=0.7)
    ax.set_title("1. Sebaran Foto per Sumber Museum", fontsize=11, fontweight="bold")
    ax.set_ylabel("Jumlah Foto")
    ax.set_ylim(0, src_counts.max() + 8)
    ax.tick_params(axis="x", labelsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for b, v in zip(bars, src_counts.values):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 0.8,
            f"{v} ({100.0 * v / len(df_processed):.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    # 2. Sebaran Jenis Lisensi Terbuka
    ax = axes[0, 1]
    lic_counts = df_processed["license"].value_counts()
    y_pos = np.arange(len(lic_counts))
    lic_colors = ["#1D4E89", "#4C956C", "#00A8B5", "#C85A32"][: len(lic_counts)]
    bars2 = ax.barh(y_pos, lic_counts.values, color=lic_colors, edgecolor="#222", linewidth=0.7)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl.replace(" (Non-Commercial Research)", "\n(Non-Commercial)") for lbl in lic_counts.index], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, lic_counts.max() + 7)
    ax.set_xlabel("Jumlah Foto")
    ax.set_title("2. Sebaran Lisensi Terbuka", fontsize=11, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for b, v in zip(bars2, lic_counts.values):
        ax.text(v + 0.6, b.get_y() + b.get_height() / 2, str(v), va="center", fontsize=9, fontweight="bold")

    # 3. Sebaran Arketipe Tokoh Wayang Golek
    ax = axes[0, 2]
    arch_counts = df_processed["archetype"].value_counts()
    y_arch = np.arange(len(arch_counts))
    bars3 = ax.barh(y_arch, arch_counts.values, color="#6C757D", edgecolor="#222", linewidth=0.7)
    for idx_b, b in enumerate(bars3):
        b.set_facecolor(["#2A6F97", "#C85A32", "#4C956C", "#E9C46A", "#9B5DE5", "#F4A261", "#577590"][idx_b % 7])
    ax.set_yticks(y_arch)
    ax.set_yticklabels(arch_counts.index, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, arch_counts.max() + 6)
    ax.set_xlabel("Jumlah Foto")
    ax.set_title("3. Keragaman Arketipe Tokoh", fontsize=11, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for b, v in zip(bars3, arch_counts.values):
        ax.text(v + 0.5, b.get_y() + b.get_height() / 2, str(v), va="center", fontsize=9, fontweight="bold")

    # 4. Resolusi Mentah vs Target 512x512
    ax = axes[1, 0]
    w_col = "orig_width" if "orig_width" in df_processed.columns else "width"
    h_col = "orig_height" if "orig_height" in df_processed.columns else "height"
    for src, (lbl, col, mk) in palette.items():
        sub = df_processed[df_processed["source"] == src]
        if not sub.empty:
            ax.scatter(sub[w_col], sub[h_col], label=lbl, color=col, marker=mk, s=50, alpha=0.85, edgecolors="#222", linewidths=0.5)
    ax.axvline(TARGET_IMAGE_SIZE, color="#444", linestyle="--", linewidth=1, alpha=0.7, label="Target 512 px")
    ax.axhline(TARGET_IMAGE_SIZE, color="#444", linestyle="--", linewidth=1, alpha=0.7)
    ax.set_title("4. Resolusi Mentah vs Target 512x512", fontsize=11, fontweight="bold")
    ax.set_xlabel("Lebar Mentah (px)")
    ax.set_ylabel("Tinggi Mentah (px)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # 5. Rasio Aspek Mentah (Justifikasi Padding Tanpa Crop)
    ax = axes[1, 1]
    ar_col = "orig_aspect_ratio" if "orig_aspect_ratio" in df_processed.columns else "aspect_ratio"
    for src, (lbl, col, _) in palette.items():
        sub = df_processed[df_processed["source"] == src]
        if not sub.empty:
            ax.hist(sub[ar_col], bins=12, alpha=0.68, label=lbl, color=col, edgecolor="#222")
    ax.axvline(1.0, color="#111", linestyle="--", linewidth=1.2, label="Persegi 1:1 (tanpa pad)")
    ax.set_title("5. Rasio Aspek Mentah (Alasan Padding)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Rasio Aspek (width / height)")
    ax.set_ylabel("Frekuensi")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # 6. Chroma Mean vs Chroma p90 (Filter Studio Berwarna)
    ax = axes[1, 2]
    for src, (lbl, col, mk) in palette.items():
        sub = df_processed[df_processed["source"] == src]
        if not sub.empty:
            ax.scatter(sub["chroma_mean"], sub["chroma_p90"], label=lbl, color=col, marker=mk, s=50, alpha=0.85, edgecolors="#222", linewidths=0.5)
    ax.axhline(10.0, color="#D62828", linestyle="--", linewidth=1.4, label="Ambang warna p90 = 10")
    ax.axvline(10.0, color="#8D99AE", linestyle=":", linewidth=1.2, label="Mean = 10 (rawan false-reject)")
    ax.set_title("6. Filter Warna Studio (Chroma Mean vs p90)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Chroma Mean (0–255)")
    ax.set_ylabel("Chroma p90 (0–255)")
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    n_proc = len(df_processed)
    pad_cnt = int(df_processed["padding_applied"].sum()) if "padding_applied" in df_processed.columns else 0
    rej_closed = (analysis or {}).get("counts", {}).get("rejected_closed_license_sourcing", 0)
    fig.suptitle(
        f"EDA Dataset Wayang Golek Jawa Barat — {n_proc} Foto Studio 512x512 Berwarna "
        f"(Padding Latar: {pad_cnt}/{n_proc} | Lisensi Tertutup Ditolak: {rej_closed})",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")

    return fig


def plot_dataset_preview_grid(
    processed_records: Sequence[dict[str, Any]],
    processed_dir: Path | str = DEFAULT_PROCESSED_DIR,
    *,
    output_path: Path | str | None = DEFAULT_PREVIEW_GRID_PATH,
    rows: int = 4,
    cols: int = 6,
    trigger_token: str = TRIGGER_TOKEN,
) -> plt.Figure:
    """Bangun dan simpan preview grid foto 512x512 terproses (`outputs/plots/dataset_preview_grid.png`)."""
    if not processed_records:
        raise ValueError("Tidak ada data terproses untuk membuat preview grid.")

    df = pd.DataFrame(processed_records)
    total_slots = rows * cols
    sources = [SOURCE_AUCKLAND, SOURCE_VA, SOURCE_TROPENMUSEUM]

    # Pilih sampel proporsional & merata dari ketiga museum agar seluruh gaya & tokoh terwakili
    selected_rows: list[pd.Series] = []
    quotas = {
        SOURCE_AUCKLAND: min(10, len(df[df["source"] == SOURCE_AUCKLAND])),
        SOURCE_VA: min(6, len(df[df["source"] == SOURCE_VA])),
        SOURCE_TROPENMUSEUM: min(8, len(df[df["source"] == SOURCE_TROPENMUSEUM])),
    }
    for src in sources:
        sub = df[df["source"] == src].reset_index(drop=True)
        q = quotas.get(src, 0)
        if q > 0 and len(sub) > 0:
            idxs = np.linspace(0, len(sub) - 1, q, dtype=int)
            for idx in idxs:
                selected_rows.append(sub.iloc[idx])

    # Lengkapi sisa slot bila masih kurang dari rows * cols
    used_ids = {r["id"] for r in selected_rows}
    for _, row in df.iterrows():
        if len(selected_rows) >= total_slots:
            break
        if row["id"] not in used_ids:
            selected_rows.append(row)
            used_ids.add(row["id"])
    selected_rows = selected_rows[:total_slots]

    proc_path = Path(processed_dir)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.55, rows * 2.95), dpi=150)
    axes_flat = np.asarray(axes).reshape(-1)

    for ax, rec in zip(axes_flat, selected_rows):
        img_file = proc_path / rec["file_name"]
        with Image.open(img_file) as im:
            ax.imshow(im.convert("RGB"))
        hint_raw = str(rec.get("character_hint", ""))
        hint_short = hint_raw if len(hint_raw) <= 21 else hint_raw[:18].rstrip() + "..."
        pad_tag = "padded" if rec.get("padding_applied") else "square"
        ax.set_title(
            f"{rec['id']} ({pad_tag})\n{hint_short}",
            fontsize=8.5,
            pad=4,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#CCCCCC")
            spine.set_linewidth(0.8)

    for ax in axes_flat[len(selected_rows) :]:
        ax.axis("off")

    fig.suptitle(
        f"Preview Grid Dataset Terproses 512x512 (Padding Latar Studio Tanpa Crop) — "
        f"Trigger Token: {trigger_token} ({len(selected_rows)} dari {len(df)} foto)",
        fontsize=12.5,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.965])

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")

    return fig


def plot_before_after_padding(
    raw_dir: Path | str,
    processed_dir: Path | str,
    sample_records: Sequence[dict[str, Any]],
) -> plt.Figure:
    """Visualisasikan perbandingan Raw (mentah) vs Processed 512x512 (padding latar tanpa crop)."""
    n = len(sample_records)
    fig, axes = plt.subplots(2, n, figsize=(n * 3.0, 6.4), dpi=130)
    if n == 1:
        axes = np.asarray(axes).reshape(2, 1)

    raw_base = Path(raw_dir)
    proc_base = Path(processed_dir)

    for col, rec in enumerate(sample_records):
        raw_file = resolve_raw_image_path(raw_base, rec["id"])
        proc_file = proc_base / rec["file_name"]

        with Image.open(raw_file) as im_raw:
            axes[0, col].imshow(ImageOps.exif_transpose(im_raw).convert("RGB"))
        axes[0, col].set_title(
            f"RAW: {rec['id']}\n{rec['orig_width']}x{rec['orig_height']} (rasio {rec['orig_aspect_ratio']:.2f})",
            fontsize=8.5,
        )
        axes[0, col].set_xticks([])
        axes[0, col].set_yticks([])

        with Image.open(proc_file) as im_proc:
            axes[1, col].imshow(im_proc.convert("RGB"))
        bg_rgb = rec.get("pad_color_rgb", [255, 255, 255])
        axes[1, col].set_title(
            f"PROCESSED: 512x512\npad L/R={rec['pad_left']}/{rec['pad_right']} | RGB={bg_rgb}",
            fontsize=8.5,
        )
        axes[1, col].set_xticks([])
        axes[1, col].set_yticks([])
        for spine in axes[1, col].spines.values():
            spine.set_edgecolor("#2A6F97")
            spine.set_linewidth(1.1)

    fig.suptitle(
        "Perbandingan Sebelum (Raw) vs Sesudah (512x512 Background Padding Tanpa Crop)",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def main() -> None:
    """Jalankan pengumpulan (jika diminta) serta pembersihan + preprocessing dataset."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Pipeline Peran 1 (Dataset Sourcing, Cleaning, 512x512 Padding & EDA)."
    )
    parser.add_argument(
        "--refresh-api",
        action="store_true",
        help="Ambil ulang katalog dan gambar mentah dari API museum sebelum preprocessing.",
    )
    parser.add_argument(
        "--skip-preprocess",
        action="store_true",
        help="Hanya jalankan pengumpulan katalog & unduhan data/raw/ tanpa preprocessing 512x512.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="[%(levelname)s] %(message)s",
    )

    if args.refresh_api or not DEFAULT_CATALOG_PATH.exists():
        summary = collect_and_download_dataset()
        print("=== RINGKASAN PENGUMPULAN DATASET WAYANG GOLEK ===")
        print(f"Katalog tersimpan : {summary['catalog_path']}")
        print(f"Folder gambar raw : {summary['raw_dir']}")
        print(f"Total item valid  : {summary['total_items']}")
        print("Sebaran per sumber:")
        for src, cnt in summary["counts_by_source"].items():
            print(f"  - {src}: {cnt}")
        print(
            f"Ditolak otomatis (lisensi tertutup): {len(summary['closed_license_rejected'])}"
        )

    if not args.skip_preprocess:
        result = clean_and_preprocess_dataset()
        analysis = result["analysis"]
        df_proc = pd.DataFrame(result["records"])
        fig_eda = plot_dataset_eda(df_proc, analysis, output_path=DEFAULT_EDA_PLOT_PATH)
        plt.close(fig_eda)
        fig_grid = plot_dataset_preview_grid(
            result["records"],
            DEFAULT_PROCESSED_DIR,
            output_path=DEFAULT_PREVIEW_GRID_PATH,
        )
        plt.close(fig_grid)

        print("\n=== RINGKASAN CLEANING & PREPROCESSING 512x512 ===")
        print(f"Folder terproses  : {DEFAULT_PROCESSED_DIR}")
        print(f"Metadata JSONL    : {DEFAULT_METADATA_JSONL_PATH}")
        print(f"Analisis JSON     : {DEFAULT_ANALYSIS_PATH}")
        print(f"Grafik EDA        : {DEFAULT_EDA_PLOT_PATH}")
        print(f"Preview Grid      : {DEFAULT_PREVIEW_GRID_PATH}")
        print(f"Total diproses    : {analysis['counts']['processed_total']}/{analysis['counts']['catalog_total']}")
        print(f"Exclude manual    : {analysis['counts']['excluded_manual']}")
        print(f"Ditolak (korup/kecil/BW/dup): "
              f"{analysis['counts']['rejected_corrupt']}/"
              f"{analysis['counts']['rejected_too_small']}/"
              f"{analysis['counts']['rejected_grayscale']}/"
              f"{analysis['counts']['rejected_duplicate']}")
        print(f"Trigger coverage  : {analysis['caption_stats']['trigger_token_coverage'] * 100:.1f}% ({TRIGGER_TOKEN})")


if __name__ == "__main__":
    main()
