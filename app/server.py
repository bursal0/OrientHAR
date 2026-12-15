"""Canlı sistem sunucusu: iPhone → WebSocket → CanliIsleyici → panel.

Çalıştırma (proje klasöründen):
    .venv/bin/python -m app.server                    # canlı mod
    .venv/bin/python -m app.server --oynat KAYIT.csv  # kayıtlı veriyi gerçek zamanlı yeniden oynatma

Model telefonda değil, Mac'te çalışır (uzaktan gerçek zamanlı çıkarım).
"""
import argparse
import asyncio
import csv
import json
import secrets
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from app.stage0_server import ensure_cert, local_ip
from src.canli import CanliIsleyici, TURKCE, varsayilan_modeller

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / "app" / "static"
KISISEL = ROOT / "data" / "raw" / "kisisel"
ETIKETLER = {tr: en for en, tr in TURKCE.items()}          # "ayakta" → "STANDING"
OTURUMLAR = {"T", "A", "B", "C", "serbest"}
CIHAZ = "iPhone 18 Pro Max"
MAKS_SATIR = 2000


class Kayit:
    """Etiketli kişisel kayıt. CSV sütunları: session_id, activity, timestamp_ms, ax, ay, az, alpha, beta, gamma; birimler ham iOS (m/s², derece/s)."""

    def __init__(self):
        self.dosya = self.yazici = self.yol = None
        self.oturum = None
        self.etiket = None
        self.satir = 0
        self.baslangic = None

    @property
    def acik(self):
        return self.dosya is not None

    def baslat(self, oturum):
        self.durdur()
        KISISEL.mkdir(parents=True, exist_ok=True)
        self.oturum, self.satir, self.baslangic = oturum, 0, time.time()
        self.yol = KISISEL / f"{oturum}_{datetime.now():%Y%m%d_%H%M%S}.csv"
        self.dosya = open(self.yol, "w", newline="")
        self.yazici = csv.writer(self.dosya)
        self.yazici.writerow(["session_id", "activity", "timestamp_ms",
                              "ax_ms2", "ay_ms2", "az_ms2", "alpha_dps", "beta_dps", "gamma_dps"])

    def yaz(self, satirlar):
        if not self.acik:
            return
        etiket = ETIKETLER.get(self.etiket, "")
        for r in satirlar:
            self.yazici.writerow([self.oturum, etiket, *(repr(v) for v in r)])
        self.satir += len(satirlar)

    def durdur(self, hz=None):
        if not self.acik:
            return None
        self.dosya.close()
        meta = {"dosya": self.yol.name, "oturum": self.oturum, "cihaz": CIHAZ, "satir": self.satir,
                "sure_sn": round(time.time() - self.baslangic, 1), "olculen_hz": hz,
                "birimler": {"ivme": "m/s² (iOS accelerationIncludingGravity)", "donus": "derece/s (rotationRate)"},
                "takis": "belin sol ön tarafı, yatay, güç düğmesi yukarıda, ekran dışarı",
                "olusturma": datetime.now().isoformat(timespec="seconds")}
        self.yol.with_suffix(".json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
        ad = self.yol.name
        self.dosya = self.yazici = None
        return ad

    def durum(self):
        return {"acik": self.acik, "oturum": self.oturum, "etiket": self.etiket, "satir": self.satir,
                "sure_sn": round(time.time() - self.baslangic, 1) if self.acik else 0,
                "dosya": self.yol.name if self.yol else None}


def kayit_oku(yol):
    """Aşama 0 (7 sütun) ya da kişisel kayıt (9 sütun) CSV'sini okur → (satırlar (N,7), etiketler)."""
    with open(yol) as f:
        okuyucu = csv.reader(f)
        baslik = next(okuyucu)
        satirlar, etiketler = [], []
        for r in okuyucu:
            if "activity" in baslik:
                etiketler.append(r[1] or None)
                satirlar.append([float(v) for v in r[2:9]])
            else:
                etiketler.append(None)
                satirlar.append([float(v) for v in r[:7]])
    return np.array(satirlar), etiketler


def olustur(token, oynatma_yolu=None, isleyici=None):
    isleyici = isleyici or CanliIsleyici()
    kayit = Kayit()
    paneller, telefonlar = set(), set()
    ek = {"mod": "oynatma" if oynatma_yolu else "canli",
          "oynatma_dosya": Path(oynatma_yolu).name if oynatma_yolu else None,
          "gercek_etiket": None, "null": 0}

    def yetkili(k):
        return secrets.compare_digest(k or "", token)

    def panel_mesaji():
        d = isleyici.durum()
        d.update(ek)
        d["kayit"] = kayit.durum()
        d["tahmin"] = isleyici.son
        return d

    async def gonder(soketler, veri):
        metin = json.dumps(veri, ensure_ascii=False)
        for ws in list(soketler):
            try:
                await ws.send_text(metin)
            except Exception:
                soketler.discard(ws)

    def komut(m):
        tip = m.get("tip")
        if tip == "etiket":
            e = m.get("etiket")
            kayit.etiket = e if e in ETIKETLER else None
        elif tip == "kayit":
            if m.get("acik") and m.get("oturum") in OTURUMLAR:
                kayit.baslat(m["oturum"])
            else:
                kayit.durdur(round(isleyici.olculen_hz(), 1))
        elif tip == "kalibrasyon":
            islem = m.get("islem")
            if islem == "sifirla":
                isleyici.kalibrasyonu_sifirla()
            elif islem in ("ac", "kapat"):
                isleyici.kalibrasyon_acik = islem == "ac"

    async def yayinci():
        son_panel = 0.0
        while True:
            await asyncio.sleep(0.1)
            sonuc = isleyici.adim()
            if sonuc:
                kisa = {"tip": "tahmin", "sinif_tr": sonuc.get("sinif_tr"), "durum": sonuc["durum"],
                        "kalibre": sonuc.get("kalibre")}
                await gonder(telefonlar, kisa)
            simdi = time.monotonic()
            if sonuc or simdi - son_panel > 0.25:
                son_panel = simdi
                await gonder(paneller, panel_mesaji())

    async def oynatici(yol):
        satirlar, etiketler = kayit_oku(yol)
        while True:
            isleyici.ham.clear()
            isleyici.son_pencere_bitis = float("-inf")
            kaydirma = time.monotonic() * 1000 - satirlar[0, 0]
            for i in range(0, len(satirlar), 12):
                grup = satirlar[i:i + 12].copy()
                bekle = (grup[-1, 0] + kaydirma) / 1000 - time.monotonic()
                if bekle > 0:
                    await asyncio.sleep(bekle)
                grup[:, 0] += kaydirma
                isleyici.ekle(grup.tolist())
                ek["gercek_etiket"] = TURKCE.get(etiketler[i + len(grup) - 1])
            await asyncio.sleep(1.0)

    @asynccontextmanager
    async def omur(app):
        gorevler = [asyncio.create_task(yayinci())]
        if oynatma_yolu:
            gorevler.append(asyncio.create_task(oynatici(oynatma_yolu)))
        try:
            yield
        finally:
            for g in gorevler:
                g.cancel()
            kayit.durdur(round(isleyici.olculen_hz(), 1))

    app = FastAPI(lifespan=omur, docs_url=None, redoc_url=None, openapi_url=None)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/telefon")
    async def telefon_sayfasi(k: str = ""):
        return FileResponse(STATIC / "telefon.html") if yetkili(k) else PlainTextResponse("izin yok", 403)

    @app.get("/panel")
    async def panel_sayfasi(k: str = ""):
        return FileResponse(STATIC / "panel.html") if yetkili(k) else PlainTextResponse("izin yok", 403)

    @app.websocket("/ws/telefon")
    async def ws_telefon(ws: WebSocket, k: str = ""):
        if not yetkili(k):
            await ws.close(code=1008)
            return
        await ws.accept()
        telefonlar.add(ws)
        try:
            while True:
                m = json.loads(await ws.receive_text())
                if m.get("tip") == "veri":
                    if ek["mod"] == "oynatma":
                        continue
                    kabul = isleyici.ekle(m.get("satirlar", [])[:MAKS_SATIR])
                    kayit.yaz(kabul)
                    ek["null"] = int(m.get("null", 0))
                else:
                    komut(m)
        except (WebSocketDisconnect, json.JSONDecodeError, RuntimeError):
            pass
        finally:
            telefonlar.discard(ws)

    @app.websocket("/ws/panel")
    async def ws_panel(ws: WebSocket, k: str = ""):
        if not yetkili(k):
            await ws.close(code=1008)
            return
        await ws.accept()
        paneller.add(ws)
        try:
            while True:
                komut(json.loads(await ws.receive_text()))
        except (WebSocketDisconnect, json.JSONDecodeError, RuntimeError):
            pass
        finally:
            paneller.discard(ws)

    app.state.isleyici, app.state.kayit = isleyici, kayit
    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oynat", help="kayıtlı CSV'yi canlı gibi yeniden oynat (panelde OYNATMA yazar)")
    ap.add_argument("--port", type=int, default=8443)
    ap.add_argument("--kisisel", action="store_true", help="src.adapt ile kişiselleştirilmiş modeli kullan")
    args = ap.parse_args()

    # Oynatmada telefon gerekmez: sunucu yalnızca bu Mac'ten erişilebilir olsun.
    ip = "127.0.0.1" if args.oynat else local_ip()
    crt, key = ensure_cert(ip)
    token = secrets.token_urlsafe(6)
    app = olustur(token, args.oynat, CanliIsleyici(*varsayilan_modeller(args.kisisel)))
    print(f"\n  iPhone (Safari): https://{ip}:{args.port}/telefon?k={token}")
    print(f"  Mac panel:       https://{ip}:{args.port}/panel?k={token}")
    print("  model:", "kişiselleştirilmiş" if args.kisisel else "UCI + iPhone, kanonik (genel)")
    if args.oynat:
        print(f"  MOD: OYNATMA ({Path(args.oynat).name}), telefon verisi kabul edilmez")
    print("  Durdurmak için Ctrl+C\n", flush=True)
    uvicorn.run(app, host=ip, port=args.port, ssl_certfile=str(crt), ssl_keyfile=str(key), log_level="warning")


if __name__ == "__main__":
    main()
