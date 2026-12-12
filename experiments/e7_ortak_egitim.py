"""E7: UCI + MotionSense ortak eğitim. Hem bel (Samsung, UCI) hem cep (iPhone, MotionSense) yerleşimini gören model.

Kişi bazlı ayrım:
  UCI: resmî test (9 kişi) korunur; val = Colab'daki 5 kişi (3,15,16,21,22); train = kalan 16 kişi.
  MotionSense: test = 8 kişi (3,6,...,24), val = 4 kişi (1,8,14,20), train = 12 kişi.
Varyantlar:
  B "ortak":          ham yön, UCI+MS birlikte
  C "ortak_kanonik":  her kayıt yürüyüşle kanonik yöne döndürülür (eğitimde gerçek etiket, val/testte B'nin
                      yürüme tahmini kullanılır; canlı sistemdeki gibi)
Seçim: val'de iki veri setinin macro-F1 ortalaması. 3 seed.
"""
import json
import sys

import numpy as np
import torch

from experiments.ortak import kaydet, kayit_no, olc
from src import datasets as ds
from src import preprocess as pp
from src.models import CNN, EN_IYI_CNN
from src.train import CIHAZ, Cetvel, egit, olasilik

ROOT = ds.ROOT
ART = ROOT / "artifacts" / "v2"
SEEDLER = (42, 7, 123)
UCI_VAL = [3, 15, 16, 21, 22]
MS_TEST = [3, 6, 9, 12, 15, 18, 21, 24]
MS_VAL = [1, 8, 14, 20]


def veri():
    Xu, yu, su = ds.uci("train")
    Xt, yt, st = ds.uci("test")
    Xm, ym, sm, _ = ds.motionsense()
    gu, gt = su * 10 + kayit_no(yu, su), st * 10 + kayit_no(yt, st)     # kayıt grubu (kalibrasyon için)
    gm = 1000 + sm
    uv = np.isin(su, UCI_VAL)
    mt, mv = np.isin(sm, MS_TEST), np.isin(sm, MS_VAL)
    mtr = ~(mt | mv)
    return {
        "tr": (np.concatenate([Xu[~uv], Xm[mtr]]), np.concatenate([yu[~uv], ym[mtr]]),
               np.concatenate([gu[~uv], gm[mtr]])),
        "uci_val": (Xu[uv], yu[uv], gu[uv]), "ms_val": (Xm[mv], ym[mv], gm[mv]),
        "uci_test": (Xt, yt, gt), "ms_test": (Xm[mt], ym[mt], gm[mt]),
    }


def grup_kalibre(X, g, yurume):
    Xc = X.copy()
    for k in np.unique(g):
        m = g == k
        if (m & yurume).sum() >= 5:
            Xc[m] = pp.dondur(X[m], pp.kalibrasyon_matrisi(X[m & yurume]))
    return Xc


def kur():
    return CNN(**EN_IYI_CNN)


def calistir(varyant, D, yurume_tahmini=None):
    Xtr, ytr, gtr = D["tr"]
    setler = {k: D[k] for k in ("uci_val", "ms_val", "uci_test", "ms_test")}
    if varyant == "ortak_kanonik":
        Xtr = grup_kalibre(Xtr, gtr, ytr == 0)
        setler = {k: (grup_kalibre(X, g, yurume_tahmini[k]), y, g) for k, (X, y, g) in setler.items()}
    cetvel = Cetvel(Xtr)
    val = [(cetvel(setler["uci_val"][0]), setler["uci_val"][1], range(6)),
           (cetvel(setler["ms_val"][0]), setler["ms_val"][1], range(5))]
    ART.mkdir(parents=True, exist_ok=True)
    (ART / f"{varyant}_scaler.json").write_text(json.dumps(cetvel.sozluk()))
    satirlar, P_ort = [], {}
    for s in SEEDLER:
        model, bilgi = egit(kur, cetvel(Xtr), ytr, val, seed=s)
        torch.save({"state_dict": model.state_dict(), "seed": s, **{k: v for k, v in bilgi.items() if k != "gecmis"}},
                   ART / f"{varyant}_s{s}.pt")
        satir = {"seed": s, "en_iyi_epoch": bilgi["en_iyi_epoch"], "sure_sn": round(bilgi["sure_sn"], 1)}
        for k in ("uci_val", "ms_val", "uci_test", "ms_test"):
            P = olasilik(model, cetvel(setler[k][0]))
            P_ort[k] = P_ort.get(k, 0) + P / len(SEEDLER)
            satir[k] = olc(setler[k][1], P.argmax(1), range(6) if k.startswith("uci") else range(5))["macro_f1"]
        satirlar.append(satir)
        print(varyant, satir, flush=True)
    topluluk = {k: olc(setler[k][1], P_ort[k].argmax(1), range(6) if k.startswith("uci") else range(5))
                for k in P_ort}
    return {"seedler": satirlar, "topluluk": topluluk}, P_ort


if __name__ == "__main__":
    print("cihaz:", CIHAZ, flush=True)
    D = veri()
    print({k: v[0].shape for k, v in D.items()}, flush=True)
    sonuc = {}
    sonuc["ortak"], P_b = calistir("ortak", D)
    yurume = {k: (P_b[k].argmax(1) == 0) & (P_b[k][:, 0] >= 0.7) for k in P_b}
    sonuc["ortak_kanonik"], _ = calistir("ortak_kanonik", D, yurume)
    kaydet("e7_ortak_egitim", sonuc)
    for v in sonuc:
        t = sonuc[v]["topluluk"]
        print(f"{v:15s} topluluk macro-F1 | UCI test {t['uci_test']['macro_f1']:.3f} acc {t['uci_test']['acc']:.3f} | "
              f"MS test {t['ms_test']['macro_f1']:.3f} acc {t['ms_test']['acc']:.3f}")
