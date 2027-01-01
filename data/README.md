# Dataset Wayang Golek Jawa Barat (`data/`)

Dataset foto studio Wayang Golek berwarna untuk fine-tuning **Stable Diffusion v1.5 LoRA** pada proyek `wayang-jabar-lora` (Peran 1 — Dataset, Preprocessing & EDA).

## Struktur Folder

```text
data/
├── raw/                                # 68 foto mentah hasil unduhan museum (di-gitignore)
├── processed/                          # 61 foto PNG 512x512 siap latih + metadata.jsonl
│   ├── *.png                           # Gambar studio 512x512 RGB (padding latar tanpa crop)
│   └── metadata.jsonl                  # Caption format Hugging Face (trigger: wynggolek_sunda)
└── metadata/
    ├── dataset_sources.yaml            # Katalog sumber, lisensi, URL, dan character_hint (68 item)
    ├── caption_overrides.yaml          # Daftar exclude manual & override caption
    └── dataset_analysis.json           # Statistik lengkap hasil cleaning & EDA
```

## Sumber Dataset & Lisensi Terbuka

Seluruh gambar dikumpulkan secara terprogram dari **tiga koleksi museum berlisensi terbuka** (tanpa Google Images). Item dengan lisensi tertutup (`"All rights reserved"`) atau hak cipta tidak pasti (`Copyright undetermined`) ditolak otomatis saat kurasi (7 item ditolak: 5 Waikato Museum `"All rights reserved"` dan 2 item dengan status hak cipta tidak terverifikasi).

| Sumber Museum | Akses API / Endpoint | Lisensi Terbuka | Katalog Mentah | Bersih (`processed/`) |
| :--- | :--- | :--- | :---: | :---: |
| **Auckland War Memorial Museum** | DigitalNZ Open API (URL `/images/medium/` anti-403) | `CC BY` (22) & `CC BY 4.0` (8) | 36 | **30** |
| **Tropenmuseum / Wereldmuseum Amsterdam** | Wikimedia Commons MediaWiki API (jeda *polite* + `Retry-After` HTTP 429) | `CC BY-SA 3.0` | 22 | **22** |
| **Victoria and Albert Museum London** | Collections API v2 + IIIF Open Access | `V&A IIIF Open Access (Non-Commercial Research)` | 10 | **9** |
| **Total** | | **100% Terbuka / Riset Akademik** | **68** | **61** |

### Pembersihan & Kurasi Manual
- **Filter otomatis (`src/dataset_prep.py`):** verifikasi integritas file (korup), batas resolusi minimum, filter hitam-putih menggunakan persentil ke-90 chroma per piksel (`chroma_p90 >= 10.0`), serta deduplikasi identik (`SHA-256`) dan *near-duplicate* RGB 32×32.
- **Exclude manual (`data/metadata/caption_overrides.yaml`):** 7 foto (`auckland_015`, `auckland_018`, `auckland_019`, `auckland_022`, `auckland_032`, `auckland_034`, `va_004`) dikeluarkan setelah inspeksi visual karena ketajaman lebih rendah, close-up tidak utuh, atau kostum modern yang kurang selaras dengan gaya Wayang Golek Sunda klasik.
- **Standardisasi `512×512` tanpa crop:** seluruh 61 gambar diubah ukurannya secara proporsional (`LANCZOS`) dengan padding warna median tepi studio (41 foto diberi padding, 20 foto sudah 1:1) agar mahkota (`makuta`/`gelung`), `tuding`, dan kain batik tetap utuh.
- **Format Caption:** setiap baris pada `data/processed/metadata.jsonl` mengikuti format Hugging Face `imagefolder` (`{"file_name": "...", "text": "wynggolek_sunda, ..."}`) dengan cakupan trigger token `wynggolek_sunda` sebesar `100%`.

## Cara Menjalankan Pipeline

Pastikan virtual environment `.venv` sudah aktif di root repositori (`d:\wayang-jabar-lora`):

```powershell
.\.venv\Scripts\Activate.ps1
```

### 1. Jalankan lewat Notebook (Disarankan untuk EDA & Inspeksi Visual)
Buka dan jalankan seluruh sel di `notebooks/01_dataset_eda.ipynb`. Notebook otomatis:
- Memuat `data/metadata/dataset_sources.yaml` dan `data/raw/` (ubah `REFRESH_FROM_API = True` bila ingin mengunduh ulang dari API museum).
- Menjalankan pembersihan, exclude manual (`data/metadata/caption_overrides.yaml`), dan resize+padding `512×512` ke `data/processed/`.
- Menghasilkan `data/processed/metadata.jsonl`, `data/metadata/dataset_analysis.json`, serta grafik `outputs/plots/dataset_eda.png` dan `outputs/plots/dataset_preview_grid.png`.

### 2. Jalankan lewat CLI (`src/dataset_prep.py`)
Menjalankan ulang pembersihan, preprocessing `512×512`, `metadata.jsonl`, statistik JSON, dan kedua grafik dari gambar mentah di `data/raw/`:

```powershell
python -m src.dataset_prep
```

Mengunduh ulang seluruh katalog dan gambar mentah dari ketiga API museum lalu memprosesnya:

```powershell
python -m src.dataset_prep --refresh-api
```

> **Menambah/mengubah exclude manual atau caption:** edit `data/metadata/caption_overrides.yaml`, lalu jalankan ulang `python -m src.dataset_prep` (atau jalankan ulang `notebooks/01_dataset_eda.ipynb`). File PNG lama yang baru di-exclude akan dibersihkan otomatis agar `data/processed/` dan `metadata.jsonl` selalu sinkron.
