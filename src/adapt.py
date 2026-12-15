"""Kendi iPhone kayıtlarınla kişiselleştirme (E8'de seçilen tarif: yalnız son katman, lr 1e-3, 5 epoch).

Kullanım (kayıtlar canlı sistemin kayıt modunda alınır, data/raw/kisisel/ altına düşer):
    .venv/bin/python -m src.adapt                 # A_*.csv ile uyarla, C_*.csv varsa önce/sonra ölç
Çıktı: artifacts/v2/kisisel_s{seed}.pt  →  canlı sistem: .venv/bin/python -m app.server --kisisel
"""
import argparse
import copy
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

from . import preprocess as pp
from .datasets import CLASSES
from .models import CNN, EN_IYI_CNN
from .train import CIHAZ, kayip_fn, olasilik, yukleyici

ROOT = Path(__file__).resolve().parent.parent
KISISEL = ROOT / "data" / "raw" / "kisisel"
V2 = ROOT / "artifacts" / "v2"
SEEDLER = (42, 7, 123)
GECIS_KIRP_MS = 3000          # etiket değişiminin ilk/son 3 sn'si atılır (telefonu yerleştirme, geçiş)


def etiketli_pencereler(oturum):
    """Oturumun tüm CSV'lerinden etiketli pencereler: her etiket bloğu ayrı ön işlenir, geçişler atılır."""
    Xs, ys = [], []
    for yol in sorted(KISISEL.glob(f"{oturum}_*.csv")):
        with open(yol) as f:
            satirlar = list(csv.reader(f))[1:]
        bloklar, onceki = [], None
        for r in satirlar:
            if r[1] != onceki:
                bloklar.append((r[1], []))
                onceki = r[1]
            bloklar[-1][1].append([float(v) for v in r[2:9]])
        for etiket, blok in bloklar:
            if etiket not in CLASSES:
                continue
            ham = np.array(blok)
            ham = ham[(ham[:, 0] >= ham[0, 0] + GECIS_KIRP_MS) & (ham[:, 0] <= ham[-1, 0] - GECIS_KIRP_MS)]
            if len(ham) < 200:
                continue
            W, _ = pp.kayittan_pencereler(ham)
            Xs.append(W)
            ys.append(np.full(len(W), CLASSES.index(etiket)))
    if not Xs:
        return None, None
    return np.concatenate(Xs), np.concatenate(ys)


def main():
    argparse.ArgumentParser(description="Kendi A/C kayıtlarınla kişiselleştirme; artifacts/v2/kisisel_s*.pt dosyalarını "
                            "yeniden yazar.").parse_args()
    cet = json.loads((V2 / "ortak_kanonik_scaler.json").read_text())
    mu, sd = np.array(cet["mu"], np.float32), np.array(cet["sd"], np.float32) + np.float32(cet["eps"])
    olcek = lambda X: ((X - mu) / sd).astype(np.float32)

    Xa, ya = etiketli_pencereler("A")
    if Xa is None:
        raise SystemExit("data/raw/kisisel/ altında etiketli A_*.csv bulunamadı")
    if (ya == 0).sum() < 5:
        raise SystemExit("A oturumunda yeterli 'yürüme' yok; kalibrasyon için en az ~10 sn yürüme gerekli")
    R = pp.kalibrasyon_matrisi(Xa[ya == 0])
    Xc, yc = etiketli_pencereler("C")
    print(f"A: {len(Xa)} pencere {np.bincount(ya, minlength=6)}", "| C:", "yok" if Xc is None else f"{len(Xc)} pencere")

    temel, kisisel = [], []
    for s in SEEDLER:
        m = CNN(**EN_IYI_CNN)
        m.load_state_dict(torch.load(V2 / f"ortak_kanonik_s{s}.pt", map_location="cpu", weights_only=True)["state_dict"])
        m = m.to(CIHAZ).eval()
        temel.append(m)
        u = copy.deepcopy(m)
        for p in u.ozellik.parameters():
            p.requires_grad = False
        torch.manual_seed(s)
        opt = torch.optim.Adam(u.siniflandirici.parameters(), lr=1e-3)
        for _ in range(5):
            u.train()
            u.ozellik.eval()
            for xb, yb in yukleyici(olcek(pp.dondur(Xa, R)), ya, True, s, batch=32):
                xb, yb = xb.to(CIHAZ), yb.to(CIHAZ)
                opt.zero_grad()
                kayip_fn(u(xb), yb).backward()
                torch.nn.utils.clip_grad_norm_(u.siniflandirici.parameters(), 1.0)
                opt.step()
        u.eval()
        kisisel.append(u)
        torch.save({"state_dict": u.state_dict(), "seed": s, "kaynak": "ortak_kanonik + A oturumu (son katman)"},
                   V2 / f"kisisel_s{s}.pt")
    if Xc is not None:
        Xc_k = olcek(pp.dondur(Xc, R))
        etiketler = sorted(set(yc.tolist()))
        for ad, mod in (("önce", temel), ("sonra", kisisel)):
            p = np.mean([olasilik(m, Xc_k) for m in mod], axis=0).argmax(1)
            print(f"C oturumu {ad:5s}: acc {accuracy_score(yc, p):.3f}  macro-F1 "
                  f"{f1_score(yc, p, labels=etiketler, average='macro', zero_division=0):.3f}")
    print("kaydedildi: artifacts/v2/kisisel_s{42,7,123}.pt")


if __name__ == "__main__":
    main()
