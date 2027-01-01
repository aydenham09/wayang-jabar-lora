"""Server HTTP lokal untuk memainkan demo RPG HTML5 Canvas di port 8090."""

from __future__ import annotations

import argparse
import functools
import http.server
import webbrowser
from pathlib import Path

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8090
GAME_DIR = Path(__file__).resolve().parent.parent / "game"


class NoCacheGameHandler(http.server.SimpleHTTPRequestHandler):
    """Nonaktifkan cache agresif agar sprite RGBA baru langsung tampil saat refresh."""

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        super().end_headers()


class ReusableThreadingHTTPServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Jalankan server lokal Wayang Parahyangan: Duel Alengka di port 8090."
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help="Alamat host lokal (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Port HTTP lokal (default: 8090)")
    parser.add_argument("--no-browser", action="store_true", help="Jangan buka browser otomatis saat server aktif")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.port == 8080:
        raise SystemExit("Port 8080 tidak digunakan pada proyek ini; pakai port 8090 atau port lain.")
    if not (GAME_DIR / "index.html").exists():
        raise SystemExit(f"File game tidak ditemukan di: {GAME_DIR / 'index.html'}")

    handler = functools.partial(NoCacheGameHandler, directory=str(GAME_DIR))
    url = f"http://{args.host}:{args.port}/"

    with ReusableThreadingHTTPServer((args.host, args.port), handler) as httpd:
        print(f"Wayang Parahyangan: Duel Alengka aktif di {url}", flush=True)
        print(f"Direktori aset: {GAME_DIR}", flush=True)
        print("Tekan Ctrl+C untuk menghentikan server.", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nServer game dihentikan.", flush=True)


if __name__ == "__main__":
    main()
