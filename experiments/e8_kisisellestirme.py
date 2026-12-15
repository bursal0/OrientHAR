"""E8: Az veriyle kişiselleştirme, MotionSense'in hiç görülmemiş iPhone kullanıcılarında.

A/B/C oturum tasarımının karşılığı (her kişi için ayrı kayıt denemeleri; bkz. docs/teknik_rapor.md §4.5):
  A (uyarlama)  = kısa denemeler (11–16), aktivite başına ~30 sn–1 dk
  C (test)      = uzun denemeler (1–9), A'dan tamamen ayrı oturumlar
Ayar seçimi (öğrenme hızı, epoch, hangi katmanlar) yalnızca MS validation kişilerinde (1,8,14,20) yapılır,
sonra MS test kişilerinde (3,6,...,24) önce/sonra raporlanır. Cetvel (μ, σ) sabit kalır.
Temel modeller: "uci" (yalnızca UCI'de eğitilmiş ana model), "ortak" (UCI+MS, E7) ve "kanonik" (UCI+MS, kanonik
yön, E7). "kanonik"te kişinin yön kalibrasyonu da A oturumunun etiketli yürüme pencerelerinden hesaplanır ve
aynı döndürme C'ye uygulanır (canlı sistemde de kalibrasyon önce gelir).
"""
import copy
import itertools
import json

import numpy as np
import torch

from experiments.e7_ortak_egitim import MS_TEST, MS_VAL
from experiments.ortak import kaydet, olc
from src import datasets as ds
from src import preprocess as pp
from src.models import CNN, EN_IYI_CNN
from src.train import CIHAZ, kayip_fn, olasilik, yukleyici

ART = ds.ROOT / "artifacts"
SEEDLER = (42, 7, 123)
IZGARA = list(itertools.product(["bas", "tum"], [1e-4, 1e-3], [5, 15]))


class SabitCetvel:
    def __init__(self, yol):
        c = json.loads(yol.read_text())
        self.mu, self.sd = np.array(c["mu"], np.float32), np.array(c["sd"], np.float32) + np.float32(c["eps"])

    def __call__(self, X):
        return ((X - self.mu) / self.sd).astype(np.float32)


def temel(tur):
    if tur == "uci":
        cetvel, dosya = SabitCetvel(ART / "scaler.json"), ART / "derin_k7_s{}.pt"
    else:
        ad = {"ortak": "ortak", "kanonik": "ortak_kanonik"}[tur]
        cetvel, dosya = SabitCetvel(ART / "v2" / f"{ad}_scaler.json"), ART / "v2" / (ad + "_s{}.pt")
    modeller = []
    for s in SEEDLER:
        m = CNN(**EN_IYI_CNN)
        m.load_state_dict(torch.load(str(dosya).format(s), map_location="cpu", weights_only=True)["state_dict"])
        modeller.append(m.to(CIHAZ).eval())
    return cetvel, modeller


def uyarla(model, Xa, ya, kip, lr, epoch, seed):
    m = copy.deepcopy(model).to(CIHAZ)
    if kip == "bas":
        for p in m.ozellik.parameters():
            p.requires_grad = False
        params = m.siniflandirici.parameters()
    else:
        params = m.parameters()
    torch.manual_seed(seed)
    opt = torch.optim.Adam(params, lr=lr)
    loader = yukleyici(Xa, ya, True, seed, batch=32)
    for _ in range(epoch):
        m.train()
        if kip == "bas":
            m.ozellik.eval()                    # dondurulan BatchNorm istatistikleri değişmesin
        for xb, yb in loader:
            xb, yb = xb.to(CIHAZ), yb.to(CIHAZ)
            opt.zero_grad()
            kayip_fn(m(xb), yb).backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
    return m.eval()


def topluluk(modeller, Xs):
    return np.mean([olasilik(m, Xs) for m in modeller], axis=0)


def kisi_deneyi(cetvel, modeller, X, y, s, t, kisi, ayar, kanonik=False):
    a, c = (s == kisi) & (t >= 11), (s == kisi) & (t <= 9)
    XA, XC = X[a], X[c]
    if kanonik:
        R = pp.kalibrasyon_matrisi(X[a & (y == 0)])
        XA, XC = pp.dondur(XA, R), pp.dondur(XC, R)
    Xa, Xc = cetvel(XA), cetvel(XC)
    once = olc(y[c], topluluk(modeller, Xc).argmax(1), range(5))
    uyarlanmis = [uyarla(m, Xa, y[a], *ayar, seed=SEEDLER[i]) for i, m in enumerate(modeller)]
    sonra = olc(y[c], topluluk(uyarlanmis, Xc).argmax(1), range(5))
    return once, sonra, uyarlanmis, int(a.sum()), int(c.sum())


if __name__ == "__main__":
    X, y, s, t = ds.motionsense()
    Xt, yt, st = ds.uci("test")
    from experiments.e7_ortak_egitim import grup_kalibre
    from experiments.ortak import kayit_no
    _, m_ham = temel("ortak")
    P_ham = np.mean([olasilik(m, temel("ortak")[0](Xt)) for m in m_ham], axis=0)
    Xt_kanonik = grup_kalibre(Xt, st * 10 + kayit_no(yt, st), (P_ham.argmax(1) == 0) & (P_ham[:, 0] >= 0.7))
    sonuc = {}
    for tur in ("uci", "ortak", "kanonik"):
        kn = tur == "kanonik"
        cetvel, modeller = temel(tur)
        secim = []
        for ayar in IZGARA:
            f1 = [kisi_deneyi(cetvel, modeller, X, y, s, t, k, ayar, kn)[1]["macro_f1"] for k in MS_VAL]
            secim.append({"kip": ayar[0], "lr": ayar[1], "epoch": ayar[2], "val_f1_ort": float(np.mean(f1))})
            print(tur, secim[-1], flush=True)
        en_iyi = max(secim, key=lambda r: r["val_f1_ort"])
        ayar = (en_iyi["kip"], en_iyi["lr"], en_iyi["epoch"])
        # unutma ölçümü: UCI test, bu modelin kendi girdi biçimiyle (kanonikte E7'deki gibi kalibre edilmiş)
        Xt_m = Xt_kanonik if kn else Xt
        uci_once = olc(yt, topluluk(modeller, cetvel(Xt_m)).argmax(1))["macro_f1"]
        kisiler = []
        for k in MS_TEST:
            once, sonra, uyarlanmis, na, nc = kisi_deneyi(cetvel, modeller, X, y, s, t, k, ayar, kn)
            uci_sonra = olc(yt, topluluk(uyarlanmis, cetvel(Xt_m)).argmax(1))["macro_f1"]
            kisiler.append({"kisi": int(k), "A_pencere": na, "C_pencere": nc,
                            "once_f1": once["macro_f1"], "sonra_f1": sonra["macro_f1"],
                            "once_acc": once["acc"], "sonra_acc": sonra["acc"],
                            "uci_test_f1_sonra": uci_sonra, "once_cm": once["cm"], "sonra_cm": sonra["cm"]})
            print(tur, k, f"önce {once['macro_f1']:.3f} → sonra {sonra['macro_f1']:.3f} | UCI {uci_once:.3f} → {uci_sonra:.3f}",
                  flush=True)
        ort = lambda a: float(np.mean([r[a] for r in kisiler]))
        sonuc[tur] = {"ayar_secimi": secim, "secilen": en_iyi, "uci_test_f1_once": uci_once, "kisiler": kisiler,
                      "ozet": {"once_f1": ort("once_f1"), "sonra_f1": ort("sonra_f1"),
                               "once_acc": ort("once_acc"), "sonra_acc": ort("sonra_acc"),
                               "uci_test_f1_sonra_ort": ort("uci_test_f1_sonra")}}
        print(tur, "ÖZET", sonuc[tur]["ozet"], "seçilen", en_iyi, flush=True)
    kaydet("e8_kisisellestirme", sonuc)
