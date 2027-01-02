"""Skrip CLI untuk mencatat prompt ke prompts/prompt_log.jsonl dan prompts/LOG_INTERAKSI_LLM.md."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

PROMPTS_DIR = Path(__file__).resolve().parent
JSONL_PATH = PROMPTS_DIR / "prompt_log.jsonl"
MD_PATH = PROMPTS_DIR / "LOG_INTERAKSI_LLM.md"

ROLE_LABELS = {
    "peran_1": "Peran 1 - Dataset & EDA (Ghaisani Zhafarina)",
    "peran_2": "Peran 2 - Training LoRA & Evaluasi (Irham Muhammad Hamzah)",
    "peran_3": "Peran 3 - Deployment & Game (Muhamad Andhika Mefiandi)",
    "peran_4": "Peran 4 - Dokumentasi, Log Prompt & QA (Bareng)",
}

STAGE_LABELS = {
    "inisiasi": "Inisiasi",
    "implementasi": "Implementasi",
    "debugging": "Perbaikan Error",
    "evaluasi": "Evaluasi",
    "optimasi": "Optimasi",
}


def load_prompt_entries(jsonl_path: Path = JSONL_PATH) -> list[dict]:
    if not jsonl_path.exists():
        return []
    entries: list[dict] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


def append_prompt_entry(
    *,
    role: str,
    member: str,
    module: str,
    stage: str,
    prompt: str,
    reason: str,
    outcome: str,
    error_message: str = "",
    timestamp: str | None = None,
    jsonl_path: Path = JSONL_PATH,
    md_path: Path = MD_PATH,
) -> dict:
    if role not in ROLE_LABELS:
        raise ValueError(f"Role tidak dikenal: '{role}'. Pilih: {list(ROLE_LABELS)}")
    if stage not in STAGE_LABELS:
        raise ValueError(f"Stage tidak dikenal: '{stage}'. Pilih: {list(STAGE_LABELS)}")

    existing = load_prompt_entries(jsonl_path)
    next_id = f"PRM-{len(existing) + 1:03d}"

    wib = timezone(timedelta(hours=7))
    ts = timestamp or datetime.now(wib).strftime("%Y-%m-%d %H:%M WIB")

    entry = {
        "id": next_id,
        "timestamp": ts,
        "role": role,
        "role_label": ROLE_LABELS[role],
        "member": member.strip(),
        "module": module.strip(),
        "stage": stage,
        "prompt": prompt.strip(),
        "reason": reason.strip(),
        "error_message": error_message.strip(),
        "outcome": outcome.strip(),
    }

    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    role_display = (
        entry["role_label"]
        if entry["member"] and entry["member"] in entry["role_label"]
        else f"{entry['role_label']} ({entry['member']})"
    )

    md_block = [
        "",
        f"### {entry['id']} - {entry['module']} ({STAGE_LABELS[stage]})",
        f"- Waktu: `{entry['timestamp']}`",
        f"- Peran: {role_display}",
        f"- Prompt: \"{entry['prompt']}\"",
        f"- Tujuan: {entry['reason']}",
    ]
    if entry["error_message"]:
        md_block.append(f"- Error: `{entry['error_message']}`")
    md_block.append(f"- Hasil: {entry['outcome']}")
    md_block.append("")

    if not md_path.exists():
        md_path.write_text("# Log Interaksi LLM - Kelompok 6\n", encoding="utf-8")
    with md_path.open("a", encoding="utf-8") as f:
        f.write("\n".join(md_block))

    return entry


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Catat prompt baru ke log Kelompok 6.")
    parser.add_argument("--role", choices=list(ROLE_LABELS), help="peran_1 .. peran_4")
    parser.add_argument("--member", help="Nama anggota")
    parser.add_argument("--module", help="File atau notebook yang dikerjakan")
    parser.add_argument("--stage", choices=list(STAGE_LABELS), help="Tahap pengerjaan")
    parser.add_argument("--prompt", help="Isi prompt")
    parser.add_argument("--reason", help="Tujuan prompt")
    parser.add_argument("--error", default="", help="Pesan error jika ada")
    parser.add_argument("--outcome", help="Hasil atau solusi")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if all([args.role, args.member, args.module, args.stage, args.prompt, args.reason, args.outcome]):
        entry = append_prompt_entry(
            role=args.role,
            member=args.member,
            module=args.module,
            stage=args.stage,
            prompt=args.prompt,
            reason=args.reason,
            error_message=args.error,
            outcome=args.outcome,
        )
    else:
        print("Catat Prompt Baru (Kelompok 6)")
        print("Role :", ", ".join(ROLE_LABELS.keys()))
        role = input("Pilih role: ").strip()
        member = input("Nama anggota: ").strip()
        module = input("File/notebook: ").strip()
        print("Stage:", ", ".join(STAGE_LABELS.keys()))
        stage = input("Pilih stage: ").strip()
        prompt = input("Isi prompt: ").strip()
        reason = input("Tujuan: ").strip()
        error_msg = input("Pesan error (kosongkan jika tidak ada): ").strip()
        outcome = input("Hasil/solusi: ").strip()
        entry = append_prompt_entry(
            role=role,
            member=member,
            module=module,
            stage=stage,
            prompt=prompt,
            reason=reason,
            error_message=error_msg,
            outcome=outcome,
        )

    print(f"Tersimpan: {entry['id']} -> {JSONL_PATH.name} & {MD_PATH.name}")


if __name__ == "__main__":
    main()
