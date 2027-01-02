# wayang-jabar-lora

Tugas Besar (Proyek 2) Mata Kuliah Generative AI (`CAK4KBB3`)  
Program Studi S-1 Informatika, Fakultas Informatika, Telkom University (TA 2026/2027-1)

Fine-tuning lokal Stable Diffusion v1.5 memakai LoRA (*Low-Rank Adaptation*) untuk menghasilkan aset karakter game RPG bergaya Wayang Golek Jawa Barat (Sunda), lengkap dengan evaluasi CLIP, ekspor sprite RGBA Unity/Godot, aplikasi Streamlit, dan game playable di browser.

## Anggota Kelompok 6 & Pembagian 4 Peran

| Peran | Penanggung Jawab | Lingkup Kerja |
| --- | --- | --- |
| Peran 1 - Dataset & EDA | Ghaisani Zhafarina (`103012300379`) | Kurasi 61 foto dari 3 museum terbuka, audit lisensi, filter warna p90, padding `512x512`, `metadata.jsonl`, EDA (`notebooks/01_dataset_eda.ipynb`) |
| Peran 2 - Training LoRA & CLIP | Irham Muhammad Hamzah (`103012330077`) | Konfigurasi YAML, training LoRA `r=16` FP16 di RTX 2070 (800 step), evaluasi CLIP Before vs After & scale sweep (`notebooks/02_training_lora_clip.ipynb`) |
| Peran 3 - Deployment & Game | Muhamad Andhika Mefiandi (`103012300016`) | Inferensi 1-pipeline di RTX 3060 6 GB, sprite RGBA `512px` & HUD `128px`, 3 paket ZIP Unity/Godot, Streamlit `app.py`, dan game RPG 3-mode (`game/`) |
| Peran 4 - Laporan, Log Prompt & QA | Kolaborasi Bersama (Ghaisani, Irham, Andhika) | Laporan tutorial Word & PDF (22 halaman), slide presentasi PPTX (12 slide), catatan log prompt (`prompts/`), dan uji otomatis (`tests/test_pipeline.py`) |

## Ringkasan Hasil Pengujian (6 Karakter RPG, Seed Identik)

| Metrik | Before (Base SD v1.5) | After Puppet LoRA (`0,85`) | After 2D RPG LoRA (`0,60`) |
| --- | :---: | :---: | :---: |
| Wayang Style Similarity (Evaluasi Raw) | `71,90` | **`87,18`** (`+15,28`) | - |
| CLIP Text-Image Score (Evaluasi Raw) | `28,49` | **`30,38`** (`+1,88`) | - |
| CLIP Roster Consistency (RGBA Sprite) | `76,20` | **`80,69`** (`+4,49`) | `75,24` |
| Wayang Style Similarity (RGBA Sprite) | `74,19` | **`83,25`** (`+9,06`) | `68,78` |
| Uji Siluet & Deviasi Garis Kaki Maks. | `6/6` (`<= 2 px`) | **`6/6` (`<= 1 px`)** | **`6/6` (`<= 1 px`)** |
| Peak VRAM Training (RTX 2070 8 GB) | - | **`3,43 GB`** (`3.429 MB`) | *(adapter sama)* |
| Peak VRAM & Latensi Demo (RTX 3060 6 GB) | `2,68 GB` | **`2,68 GB`** | **`2,68 GB`** (`5,71 dtk/gbr`) |
| Ukuran Bobot Adapter (`.safetensors`) | - | **`12,20 MB`** (`0,370%` param U-Net) | *(adapter sama)* |

![Perbandingan Character Select RPG - Before vs After](outputs/plots/mockup_character_select_before_vs_after.png)
![Mockup Pertempuran RPG 2D](outputs/plots/mockup_battle_scene_2d_rpg.png)

## Struktur Proyek

```text
wayang-jabar-lora/
├── app.py                              # Web UI Streamlit (4 tab)
├── configs/train_lora_sd15.yaml        # Hyperparameter training LoRA SD v1.5
├── data/                               # 61 foto 512x512 bersih + metadata.jsonl + audit lisensi
├── docs/                               # Laporan (.docx & .pdf), slide (.pptx), dan screenshot live
├── game/                               # Game RPG 2D HTML5 Canvas (3 mode sprite live)
├── notebooks/
│   ├── 01_dataset_eda.ipynb            # Peran 1: kurasi dataset, preprocessing, dan EDA
│   ├── 02_training_lora_clip.ipynb     # Peran 2: training LoRA 800 step dan evaluasi CLIP
│   └── 03_sprite_dan_demo.ipynb        # Peran 3: ekspor sprite RGBA, kohesi roster, dan ZIP
├── outputs/                            # Bobot LoRA 12,20 MB, log CSV/JSON, grafik, mockup, paket ZIP
├── prompts/                            # Catatan log prompt LLM dan CLI pencatat prompt
├── scripts/
│   ├── play_game.py                    # Server lokal game RPG di port 8090
│   └── build_laporan_word.py           # Skrip pembuat laporan Word (.docx)
├── src/                                # dataset_prep.py, lora_trainer.py, evaluator.py, inference.py, game_asset.py
├── tests/test_pipeline.py              # Suite uji otomatis pytest
└── requirements.txt
```

## Instalasi & Cara Menjalankan

```powershell
git clone https://github.com/aydenham09/wayang-jabar-lora.git
cd wayang-jabar-lora

uv venv .venv --python 3.12
.\.venv\Scripts\Activate.ps1

# GPU NVIDIA (CUDA 12.6)
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# Atau CPU only (tanpa GPU diskret)
# uv pip install torch torchvision

uv pip install -r requirements.txt
```

Menjalankan demo lokal dan pengujian:

```powershell
# 1. Web UI Streamlit (Before vs After, Studio Ekspor ZIP, Dashboard)
streamlit run app.py

# 2. Demo Game RPG di browser (http://127.0.0.1:8090)
python scripts/play_game.py

# 3. Pengujian otomatis seluruh modul & artefak
pytest -v tests/test_pipeline.py
```

## Dokumen Deliverable

- **Laporan Tutorial Word (editable):** [docs/Laporan_Tugas_Besar_Kelompok6_Wayang_Golek_LoRA.docx](docs/Laporan_Tugas_Besar_Kelompok6_Wayang_Golek_LoRA.docx)
- **Laporan Tutorial PDF (22 halaman):** [docs/Laporan_Tugas_Besar_Kelompok6_Wayang_Golek_LoRA.pdf](docs/Laporan_Tugas_Besar_Kelompok6_Wayang_Golek_LoRA.pdf)
- **Slide Presentasi PowerPoint (12 slide):** [docs/Kelompok6_Final_Project_Wayang_Golek_LoRA.pptx](docs/Kelompok6_Final_Project_Wayang_Golek_LoRA.pptx)
- **Catatan Log Prompt LLM:** [prompts/LOG_INTERAKSI_LLM.md](prompts/LOG_INTERAKSI_LLM.md)
