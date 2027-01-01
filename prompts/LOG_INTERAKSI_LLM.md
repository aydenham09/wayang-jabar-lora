# Log Interaksi LLM — Kelompok 6

Mata Kuliah: Generative AI (`CAK4KBB3`) — TA 2026/2027-1  
Repositori: `aydenham09/wayang-jabar-lora`

Pembagian peran:
- Peran 1 (Data Engineer): Ghaisani Zhafarina (`103012300379`)
- Peran 2 (ML / Fine-Tuning): Irham Muhammad Hamzah (`103012330077`)
- Peran 3 (Deployment & Game): Muhamad Andhika Mefiandi (`103012300016`)
- Peran 4 (Dokumentasi, Prompt Log & QA): Bersama (Ghaisani, Irham, Andhika)

Gunakan `python prompts/record_prompt.py` setiap selesai satu sesi prompt atau perbaikan error agar entri masuk ke file ini dan `prompts/prompt_log.jsonl`.

---

## Catatan Sesi

### PRM-001 — configs/train_lora_sd15.yaml, src/lora_trainer.py, notebooks/02_training_lora_clip.ipynb (Implementasi)
- Waktu: `2027-01-01 22:22 WIB`
- Peran: Peran 2 - Training LoRA & Evaluasi (Irham Muhammad Hamzah) (Irham Muhammad Hamzah)
- Prompt: "Buatkan konfigurasi dan kode training LoRA SD v1.5 (r=16, FP16) yang muat di RTX 2070 8 GB pakai 61 dataset Wayang Golek dari Peran 1, lalu jalankan 800 step beserta validasi tiap 200 step"
- Tujuan: Melatih gaya visual Wayang Golek Sunda secara lokal tanpa OOM dan memantau progres visual Step 0 sampai 800
- Hasil: Training 800 step selesai (53 epoch), Peak VRAM 3429 MB, epoch avg loss turun 16.4% (0.06634 -> 0.05543), bobot pytorch_lora_weights.safetensors 12.20 MB (256 tensor finite)

### PRM-002 — src/evaluator.py, notebooks/02_training_lora_clip.ipynb (Evaluasi)
- Waktu: `2027-01-01 22:22 WIB`
- Peran: Peran 2 - Training LoRA & Evaluasi (Irham Muhammad Hamzah) (Irham Muhammad Hamzah)
- Prompt: "Buatkan evaluasi CLIP Before vs After (Base SD 1.5 vs LoRA scale 0.85) pada 6 karakter RPG dengan seed identik plus LoRA scale sweep 0.0 sampai 1.1"
- Tujuan: Membuktikan peningkatan gaya Wayang Golek dan kesesuaian prompt secara objektif dibanding model dasar
- Hasil: Wayang Style Similarity naik 71.90 -> 87.18 (+15.28) dan CLIP Text Score naik 28.49 -> 30.38 (+1.88); seluruh grafik dan grid perbandingan tersimpan di notebook
