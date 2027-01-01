# wayang-jabar-lora

Tugas Besar (Proyek 2) Mata Kuliah Generative AI (`CAK4KBB3`)  
Program Studi S-1 Informatika, Telkom University — TA 2026/2027-1

Fine-tuning lokal Stable Diffusion v1.5 menggunakan LoRA (*Low-Rank Adaptation*) untuk menghasilkan aset karakter game bergaya Wayang Golek Jawa Barat.

## Anggota Kelompok 6

- **Ghaisani Zhafarina** (`103012300379`) — Dataset, Preprocessing & EDA
- **Irham Muhammad Hamzah** (`103012330077`) — Fine-Tuning LoRA & Evaluasi CLIP
- **Muhamad Andhika Mefiandi** (`103012300016`) — Deployment, Ekspor Sprite RGBA, UI Streamlit & Demo Game
- **Kolaborasi Bersama** — Dokumentasi Tutorial, Log Prompt & Pengujian (`pytest`)

## Struktur Proyek

```text
wayang-jabar-lora/
├── configs/        # Konfigurasi hyperparameter training LoRA
├── data/           # Metadata lisensi & dataset 512x512 terproses
├── docs/           # Laporan tutorial (PDF/MD), slide PPTX, dan catatan teknis
├── game/           # Demo game RPG 2D berbasis browser (HTML5 Canvas)
├── notebooks/      # Jupyter Notebook per tahap (dataset, training, ekspor aset)
├── outputs/        # Bobot LoRA (.safetensors), grafik, log evaluasi, dan aset sprite
├── prompts/        # Catatan prompt LLM (LOG_INTERAKSI_LLM.md & prompt_log.jsonl)
├── scripts/        # Skrip pendukung (server game, export PDF/PPTX)
├── src/            # Modul helper Python
├── tests/          # Unit test (pytest)
└── requirements.txt
```

## Instalasi Lingkungan

```powershell
git clone https://github.com/aydenham09/wayang-jabar-lora.git
cd wayang-jabar-lora

uv venv .venv --python 3.12
.\.venv\Scripts\Activate.ps1

# GPU NVIDIA (CUDA 12.6)
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# Atau CPU only (untuk preprocessing / dokumentasi)
# uv pip install torch torchvision

uv pip install -r requirements.txt
```
