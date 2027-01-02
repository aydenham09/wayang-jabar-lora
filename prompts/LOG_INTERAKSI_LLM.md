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

### PRM-003 — src/inference.py, src/game_asset.py, notebooks/03_sprite_dan_demo.ipynb (Implementasi)
- Waktu: `2027-01-01 23:40 WIB`
- Peran: Peran 3 - Deployment & Game (Muhamad Andhika Mefiandi) (Muhamad Andhika Mefiandi)
- Prompt: "Buatkan modul src/inference.py (1 pipeline SD v1.5 hemat VRAM RTX 3060 6 GB dengan switch Before vs After dan preset 2D Stylized RPG 0.60 & Puppet Wayang 0.85), src/game_asset.py (rembg RGBA 512px foot-aligned, HUD 128px, uji siluet, CLIP konsistensi roster, paket ZIP Unity/Godot), dan jalankan notebooks/03_sprite_dan_demo.ipynb"
- Tujuan: Menghasilkan pipeline inferensi lokal hemat VRAM, mengonversi 6 karakter Before/After/2D ke aset game RGBA siap impor Unity & Godot, serta menyimpan metrik kelayakan game dan mockup visual
- Hasil: 1 pipeline SD v1.5 FP16 (Peak VRAM 2681.5 MB, 5.71 s/img), 18 sprite 512x512 RGBA & 18 HUD 128x128 lulus uji siluet 6/6 (deviasi kaki <=1 px), CLIP Roster Consistency naik 76.20 -> 80.69 (+4.49), Wayang Style naik 74.19 -> 83.25 (+9.06), 3 paket ZIP Unity/Godot dan log JSON terverifikasi

### PRM-004 — app.py, .streamlit/config.toml (Implementasi)
- Waktu: `2027-01-01 23:40 WIB`
- Peran: Peran 3 - Deployment & Game (Muhamad Andhika Mefiandi) (Muhamad Andhika Mefiandi)
- Prompt: "Buatkan aplikasi Web UI lokal app.py pakai Streamlit yang simpel dan rapi dengan sidebar GPU/VRAM, mode gaya 2D 0.60 / Puppet 0.85, slider parameter, toggle hapus background, dan 4 tab (Before vs After, Game Asset Studio, Uji Kelayakan Game & Mockup, Kurva Training & Evaluasi CLIP)"
- Tujuan: Menyediakan antarmuka studio lokal tanpa reload model ganda agar dosen dan developer game bisa menguji LoRA, membuat sprite kustom, mengunduh ZIP Unity/Godot, dan meninjau hasil Peran 1-3
- Hasil: app.py berjalan dengan 4 tab fungsional, 0 peringatan deprecation, lolos uji E2E AppTest termasuk inferensi GPU langsung Tab 1 (Before 4.42s / After 3.82s, VRAM 2681.5 MB) dan Tab 2 (sprite 512px + HUD 128px + ZIP 6 file valid)

### PRM-005 — game/index.html, game/style.css, game/game.js, scripts/play_game.py (Implementasi)
- Waktu: `2027-01-01 23:40 WIB`
- Peran: Peran 3 - Deployment & Game (Muhamad Andhika Mefiandi) (Muhamad Andhika Mefiandi)
- Prompt: "Buatkan game RPG 2D HTML5 Canvas Wayang Parahyangan: Duel Alengka di game/ dengan 5 hero + upload PNG kustom Streamlit, switch live 3 mode saat battle, 2 ronde lawan Final Boss Prabu Rahwana, 4 skill, timing bar Critical Hit & Perfect Parry, SFX pentatonis Web Audio API + mute, dan server lokal scripts/play_game.py di port 8090"
- Tujuan: Membuktikan aset sprite RGBA 512px dan HUD 128px hasil LoRA benar-benar bisa langsung dimainkan di browser dengan perbandingan visual live antar 3 mode
- Hasil: Game RPG 2D HTML5 Canvas + server ThreadingHTTPServer port 8090 terverifikasi (node --check & py_compile bersih, seluruh 39 route HTML/CSS/JS dan 36 aset sprite/HUD merespons HTTP 200)

### PRM-006 — docs/, README.md, tests/test_pipeline.py, scripts/build_laporan_word.py (Implementasi)
- Waktu: `2027-01-02 21:26 WIB`
- Peran: Peran 4 - Dokumentasi, Log Prompt & QA (Bareng) (Kelompok 6 (Irham, Ghaisani, Andhika))
- Prompt: "Susun laporan akhir Word (.docx) bergaya akademik hitam Times New Roman dengan logo Telkom University dan screenshot live lalu ekspor ke PDF, bangun slide presentasi 12 halaman dengan PptxGenJS tanpa AI slop, lengkapi unit test pytest, dan perbarui README utama"
- Tujuan: Menyelesaikan seluruh deliverable dokumentasi, presentasi, dan pengujian akhir untuk Tugas Besar Proyek 2
- Hasil: Laporan Word & PDF 22 halaman (metadata bersih), PPTX 12 slide (chart native PowerPoint, 100% lulus visual QA), 9/9 pytest lulus, dan README diperbarui
