"""Deneylerde ortak yardımcılar: metrikler, kalibrasyon, sonuç kaydı."""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src import preprocess as pp

ROOT = Path(__file__).resolve().parent.parent
SONUC = ROOT / "results"
KISA = ["yürüme", "çıkma", "inme", "oturma", "ayakta", "uzanma"]


def olc(y, p, siniflar=range(6)):
    siniflar = list(siniflar)
    return {"acc": float(accuracy_score(y, p)),
            "macro_f1": float(f1_score(y, p, labels=siniflar, average="macro", zero_division=0)),
            "sinif_f1": {KISA[k]: float(v) for k, v in
                         zip(siniflar, f1_score(y, p, labels=siniflar, average=None, zero_division=0))},
            "cm": confusion_matrix(y, p, labels=list(range(6))).tolist()}


def kisi_kalibre(X, s, yurume_maskesi):
    """Her kişi için yürüme pencerelerinin yerçekimi yönünü G_REF'e döndürür (not defterinin 25. hücresiyle aynı)."""
    Xc = X.copy()
    for kisi in np.unique(s):
        m = s == kisi
        ref = m & yurume_maskesi
        if ref.sum() >= 5:
            Xc[m] = pp.dondur(X[m], pp.kalibrasyon_matrisi(X[ref]))
    return Xc


def kaydet(ad, veri):
    SONUC.mkdir(exist_ok=True)
    (SONUC / f"{ad}.json").write_text(json.dumps(veri, indent=2, ensure_ascii=False))


def kayit_no(y, s):
    """UCI'de her kişinin 1. ve 2. kaydını ayırır (2. kayıtta telefonu kişi kendisi takmış)."""
    no = np.zeros(len(y), dtype=int)
    for kisi in np.unique(s):
        idx = np.where(s == kisi)[0]
        sinir = np.r_[0, np.where(np.diff(y[idx]) != 0)[0] + 1, len(idx)]
        sayac = {}
        for a, b in zip(sinir[:-1], sinir[1:]):
            k = y[idx[a]]
            sayac[k] = sayac.get(k, 0) + 1
            no[idx[a:b]] = min(sayac[k], 2)
    return no
