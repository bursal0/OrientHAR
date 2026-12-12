"""Aşama 0: iPhone sensör testi için yerel HTTPS sunucusu (ek paket gerektirmez)."""
import json
import math
import ssl
import subprocess
from datetime import datetime
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / "app" / "static"
RAW = ROOT / "data" / "raw"
CERTS = ROOT / ".certs"
PORT = 8443
MAX_BYTES = 5_000_000
HEADER = "timestamp_ms,ax_ms2,ay_ms2,az_ms2,alpha_dps,beta_dps,gamma_dps"


def local_ip():
    for iface in ("en0", "en1"):
        out = subprocess.run(["ipconfig", "getifaddr", iface], capture_output=True, text=True)
        if out.returncode == 0:
            return out.stdout.strip()
    raise SystemExit("Wi-Fi adresi bulunamadı. Mac Wi-Fi'ye bağlı mı?")


def ensure_cert(ip):
    """Adrese özel, kendinden imzalı, 30 günlük sertifika üretir."""
    CERTS.mkdir(mode=0o700, exist_ok=True)
    crt, key = CERTS / f"{ip}.crt", CERTS / f"{ip}.key"
    fresh = crt.exists() and key.exists() and subprocess.run(
        ["/usr/bin/openssl", "x509", "-checkend", "0", "-noout", "-in", str(crt)],
        capture_output=True).returncode == 0
    if not fresh:
        subprocess.run(
            ["/usr/bin/openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "30",
             "-keyout", str(key), "-out", str(crt), "-subj", f"/CN={ip}",
             "-addext", f"subjectAltName=IP:{ip}", "-addext", "extendedKeyUsage=serverAuth"],
            check=True, capture_output=True)
        key.chmod(0o600)
    return crt, key


def to_csv(rows):
    """Satırları doğrular; null veya bozuk değer varsa ValueError verir."""
    if not isinstance(rows, list) or not rows:
        raise ValueError("satır yok")
    lines = [HEADER]
    for r in rows:
        ok = isinstance(r, list) and len(r) == 7 and all(
            type(v) in (int, float) and math.isfinite(v) for v in r)
        if not ok:
            raise ValueError("her satır 7 sonlu sayı olmalı")
        lines.append(",".join(map(repr, r)))
    return "\n".join(lines) + "\n"


class Handler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def reply(self, code, text):
        body = text.encode()
        self.send_response(code)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != "/save":
            return self.reply(404, "yok")
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= MAX_BYTES:
                return self.reply(413, "boyut uygun değil")
            csv = to_csv(json.loads(self.rfile.read(size)))
        except ValueError as e:
            return self.reply(400, f"geçersiz veri: {e}")
        RAW.mkdir(parents=True, exist_ok=True)
        name = f"stage0_{datetime.now():%Y%m%d_%H%M%S_%f}.csv"
        (RAW / name).write_text(csv)
        self.reply(200, name)


if __name__ == "__main__":
    ip = local_ip()
    crt, key = ensure_cert(ip)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(crt, key)
    server = ThreadingHTTPServer((ip, PORT), partial(Handler, directory=str(STATIC)))
    server.socket = ctx.wrap_socket(server.socket, server_side=True, do_handshake_on_connect=False)
    print(f"iPhone Safari'de aç: https://{ip}:{PORT}   (durdurmak için Ctrl+C)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
