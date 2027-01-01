# Log Prompt (`prompts/`)

Folder ini dipakai untuk mencatat prompt dan proses debugging selama pengerjaan proyek.

## Isi
- `LOG_INTERAKSI_LLM.md` — catatan kronologis yang bisa dibaca langsung.
- `prompt_log.jsonl` — catatan format JSONL untuk pengecekan otomatis di `pytest`.
- `record_prompt.py` — skrip CLI untuk menambah entri ke kedua file di atas sekaligus.

## Penggunaan

Mode interaktif:

```powershell
python prompts/record_prompt.py
```

Mode argumen langsung:

```powershell
python prompts/record_prompt.py `
  --role peran_1 `
  --member "Ghaisani Zhafarina" `
  --module "src/dataset_prep.py" `
  --stage debugging `
  --prompt "Perbaiki filter hitam-putih supaya foto studio latar putih tetap lolos" `
  --reason "Mean chroma terlalu rendah karena dominasi latar putih" `
  --error "Color studio images rejected by grayscale check" `
  --outcome "Ganti ke persentil ke-90 chroma per piksel (p90 >= 10.0)"
```
