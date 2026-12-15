"""UCI HAR: ana modelin eğitim eğrileri ve test hata matrisi → results/uci_egri_ve_hata.json, figures m8, m9.

1) Eğitim eğrileri: derin_k7 (3 blok, 32/64/128, k=7) Colab'daki tarifle (Adam 1e-3, batch 64, gradyan kırpma 1,0,
   val macro-F1 ile erken durdurma, sabır 5) Mac'te 3 seed ile yeniden eğitilir; her epoch'ta train/val kaybı ve
   macro-F1 kaydedilir. Colab ağırlıkları değişmez; bu yalnızca eğitim sürecini göstermek içindir.
2) Hata matrisi: repodaki Colab modelleri (artifacts/derin_k7_s*.pt, 3 seed topluluğu) ve aynı 30 özellikli
   SVM, resmî 9 test kişisinde.

    .venv/bin/python -m experiments.uci_egri_ve_hata
"""
import copy
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.datasets import uci
from src.inference import Topluluk
from src.models import CNN, EN_IYI_CNN
from src.train import CIHAZ, kayip_fn, olasilik, yukleyici

ROOT = Path(__file__).resolve().parent.parent
F = ROOT / "results" / "figures"
KISA6 = ["yürüme", "çıkma", "inme", "oturma", "ayakta", "uzanma"]
SEEDLER = [42, 7, 123]


@torch.inference_mode()
def kayip_ve_f1(model, Xs, y):
    p = olasilik(model, Xs)
    kayip = float(-np.log(p[np.arange(len(y)), y] + 1e-12).mean())
    return kayip, float(f1_score(y, p.argmax(1), average="macro"))


def egit_egri(Xs_tr, y_tr, Xs_val, y_val, seed, max_epoch=30, sabir=5):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = CNN(**EN_IYI_CNN).to(CIHAZ)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loader = yukleyici(Xs_tr, y_tr, True, seed)
    gecmis, en_iyi, bekleme = [], -1.0, 0
    for epoch in range(1, max_epoch + 1):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(CIHAZ), yb.to(CIHAZ)
            opt.zero_grad()
            kayip = kayip_fn(model(xb), yb)
            kayip.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        tk, tf = kayip_ve_f1(model, Xs_tr, y_tr)
        vk, vf = kayip_ve_f1(model, Xs_val, y_val)
        gecmis.append({"epoch": epoch, "train_kayip": tk, "train_f1": tf, "val_kayip": vk, "val_f1": vf})
        print(f"  seed {seed} epoch {epoch:2d} | train {tk:.3f} / {tf:.3f} | val {vk:.3f} / {vf:.3f}")
        if vf > en_iyi:
            en_iyi, bekleme, en_iyi_epoch = vf, 0, epoch
        else:
            bekleme += 1
            if bekleme >= sabir:
                break
    return {"seed": seed, "en_iyi_epoch": en_iyi_epoch, "en_iyi_val_f1": en_iyi, "gecmis": gecmis}


def ozellik(X):
    return np.concatenate([X.mean(1), X.std(1), X.min(1), X.max(1), np.sqrt((X ** 2).mean(1))], 1)


def cm_ciz(ax, cm, baslik):
    oran = cm / cm.sum(1, keepdims=True)
    ax.imshow(oran, cmap="Blues", vmin=0, vmax=1)
    for i in range(6):
        for j in range(6):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=9,
                    color="white" if oran[i, j] > 0.6 else "#14213D")
    ax.set_xticks(range(6), KISA6, rotation=40, ha="right")
    ax.set_yticks(range(6), KISA6)
    ax.set_xlabel("tahmin")
    ax.set_ylabel("gerçek")
    ax.set_title(baslik, loc="left")
    ax.grid(False)


def main():
    Xtr, ytr, st = uci("train")
    Xte, yte, _ = uci("test")
    cetvel = json.loads((ROOT / "artifacts" / "scaler.json").read_text())
    val = np.isin(st, cetvel["val_subjects"])
    mu, sd, eps = np.array(cetvel["mu"], dtype=np.float32), np.array(cetvel["sd"], dtype=np.float32), cetvel["eps"]
    olc = lambda X: ((X - mu) / (sd + eps)).astype(np.float32)

    # 1) eğitim eğrileri
    egriler = [egit_egri(olc(Xtr[~val]), ytr[~val], olc(Xtr[val]), ytr[val], s) for s in SEEDLER]

    # 2) test hata matrisleri
    svm = make_pipeline(StandardScaler(), SVC(C=10, gamma="scale")).fit(ozellik(Xtr[~val]), ytr[~val])
    p_svm = svm.predict(ozellik(Xte))
    cnn = Topluluk(ROOT / "artifacts", desen="derin_k7_s{}.pt", cetvel_dosyasi="scaler.json")
    p_cnn = cnn.olasilik(Xte).argmax(1)
    cm_svm, cm_cnn = confusion_matrix(yte, p_svm), confusion_matrix(yte, p_cnn)
    hata = cm_cnn.sum() - np.trace(cm_cnn)
    otur_ayakta = cm_cnn[3, 4] + cm_cnn[4, 3]
    sonuc = {
        "egriler": egriler,
        "test": {
            "svm": {"macro_f1": f1_score(yte, p_svm, average="macro"), "cm": cm_svm.tolist()},
            "derin_k7_topluluk": {"macro_f1": f1_score(yte, p_cnn, average="macro"), "cm": cm_cnn.tolist()},
            "yurume_to_cikma": {"svm": int(cm_svm[0, 1]), "cnn": int(cm_cnn[0, 1])},
            "yurume_recall": {"svm": cm_svm[0, 0] / cm_svm[0].sum(), "cnn": cm_cnn[0, 0] / cm_cnn[0].sum()},
            "otur_ayakta_hata_payi": {"otur_ayakta": int(otur_ayakta), "toplam_hata": int(hata),
                                      "oran": otur_ayakta / hata},
        },
    }
    (ROOT / "results" / "uci_egri_ve_hata.json").write_text(json.dumps(sonuc, indent=2, default=float))

    renk = {42: "#2a78d6", 7: "#eb6834", 123: "#1baf7a"}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    for e in egriler:
        g = e["gecmis"]
        ep = [r["epoch"] for r in g]
        c = renk[e["seed"]]
        a1.plot(ep, [r["train_kayip"] for r in g], color=c, lw=1.8, label=f"train (seed {e['seed']})")
        a1.plot(ep, [r["val_kayip"] for r in g], color=c, lw=1.8, ls="--", label=f"val (seed {e['seed']})")
        a2.plot(ep, [r["train_f1"] for r in g], color=c, lw=1.8)
        a2.plot(ep, [r["val_f1"] for r in g], color=c, lw=1.8, ls="--")
        a2.scatter([e["en_iyi_epoch"]], [e["en_iyi_val_f1"]], color=c, zorder=3, s=40)
    a1.set_title("Kayıp (CrossEntropy)", loc="left")
    a2.set_title("Macro-F1 (nokta: erken durdurmanın seçtiği epoch)", loc="left")
    for a in (a1, a2):
        a.set_xlabel("epoch")
    a1.legend(fontsize=8, ncol=2, frameon=False)
    fig.suptitle("Ana model derin_k7: eğitim süreci (düz çizgi train, kesikli validation)", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(F / "m8_egitim_egrisi.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.8))
    cm_ciz(a1, cm_svm, f"SVM, test (macro-F1 {sonuc['test']['svm']['macro_f1']:.3f})")
    cm_ciz(a2, cm_cnn, f"1D-CNN derin_k7, test (macro-F1 {sonuc['test']['derin_k7_topluluk']['macro_f1']:.3f})")
    fig.tight_layout()
    fig.savefig(F / "m9_cm_uci_test.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps(sonuc["test"]["yurume_to_cikma"]), json.dumps(sonuc["test"]["otur_ayakta_hata_payi"],
                                                                     default=float))


if __name__ == "__main__":
    main()
