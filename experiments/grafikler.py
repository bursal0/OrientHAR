"""Rapor ve sunum grafikleri → results/figures/*.png

Colab'da üretilen sayılar (notebooks/02_modeller_dlP.ipynb, 6, 15, 17 ve 23–25. hücreler) burada sabit
olarak yazılıdır; Mac'te üretilenler results/*.json dosyalarından okunur.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
F = R / "figures"
F.mkdir(parents=True, exist_ok=True)

MAVI, TURUNCU, YESIL, GRI = "#2a78d6", "#eb6834", "#1baf7a", "#888780"
plt.rcParams.update({"figure.dpi": 160, "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "axes.axisbelow": True})
KISA6 = ["yürüme", "çıkma", "inme", "oturma", "ayakta", "uzanma"]


def kaydet(fig, ad):
    fig.tight_layout()
    fig.savefig(F / f"{ad}.png", bbox_inches="tight")
    plt.close(fig)


def yatay_cubuk(etiketler, degerler, baslik, ad, renkler=None, vurgu=None, xmin=0.0):
    fig, ax = plt.subplots(figsize=(7, 0.55 * len(etiketler) + 1.2))
    renkler = renkler or [MAVI] * len(etiketler)
    bars = ax.barh(etiketler[::-1], degerler[::-1], color=renkler[::-1], height=0.6)
    ax.bar_label(bars, labels=[f"{v:.3f}" for v in degerler[::-1]], padding=4)
    ax.set_xlim(xmin, 1.0)
    ax.set_title(baslik, loc="left")
    ax.grid(axis="y", visible=False)
    kaydet(fig, ad)


# 1) UCI test: model karşılaştırması (macro-F1, 3 seed topluluğu; SVM tek model)
yatay_cubuk(["SVM (30 özellik)", "1D-CNN temel", "CNN-LSTM", "1D-CNN derin_k7", "derin_k7 + yürüyüş kalibrasyonu*"],
            [0.816, 0.888, 0.888, 0.903, 0.925],
            "UCI HAR test (9 kişi), macro-F1", "m1_uci_model_karsilastirma",
            renkler=[GRI, MAVI, MAVI, MAVI, YESIL], xmin=0.6)

# 2) seed dağılımı (validation, not defterinin 15. hücresi)
fig, ax = plt.subplots(figsize=(7, 3.2))
veri = {"temel": [0.917, 0.925, 0.915], "k7": [0.928, 0.919, 0.922], "k9": [0.909, 0.928, 0.905],
        "genis_k7": [0.931, 0.910, 0.912], "derin_k7": [0.931, 0.928, 0.929], "derin_k7_d5": [0.924, 0.923, 0.932],
        "CNN-LSTM": [0.914, 0.914, 0.908]}
for i, (ad, d) in enumerate(veri.items()):
    ax.scatter([i] * 3, d, color=MAVI, s=40, zorder=3)
    ax.hlines(np.mean(d), i - 0.25, i + 0.25, color=TURUNCU, lw=2.5)
ax.axhline(0.838, color=GRI, ls=":", lw=1.5)
ax.text(len(veri) - 0.5, 0.840, "SVM 0,838", color=GRI, fontsize=9, ha="right")
ax.set_xticks(range(len(veri)), list(veri), rotation=20)
ax.set_ylabel("validation macro-F1")
ax.set_title("Mimari araması: her nokta bir seed, çizgi ortalama", loc="left")
kaydet(fig, "m2_mimari_arama")

# 3) oturma/ayakta: 1. kayıt (telefon sabit) vs 2. kayıt (kişi kendisi taktı), not defterinin 24–25. hücreleri
fig, ax = plt.subplots(figsize=(7, 3.4))
x = np.arange(2)
ax.bar(x - 0.2, [86.7, 73.5], 0.38, color=GRI, label="kalibrasyonsuz")
ax.bar(x + 0.2, [89.0, 82.8], 0.38, color=YESIL, label="yürüyüş kalibrasyonu", hatch="//", edgecolor="white")
for xi, v in zip(list(x - 0.2) + list(x + 0.2), [86.7, 73.5, 89.0, 82.8]):
    ax.text(xi, v + 1, f"%{v:.1f}", ha="center", fontsize=10)
ax.set_xticks(x, ["1. kayıt: telefon belin solunda sabit", "2. kayıt: telefonu kişi kendisi taktı"])
ax.set_ylim(50, 100)
ax.set_ylabel("oturma/ayakta doğru %")
ax.set_title("UCI test: hatanın kaynağı telefonun takılış şekli", loc="left")
ax.legend(frameon=False, loc="lower left")
kaydet(fig, "m3_takis_kalibrasyon")

# 4) veri setleri arası: UCI test ve MotionSense (iPhone, cep) test
e6 = json.loads((R / "e6_motionsense_aktarim.json").read_text())
e7 = json.loads((R / "e7_ortak_egitim.json").read_text())
modeller = ["Yalnız UCI", "UCI + iPhone verisi", "UCI + iPhone verisi,\nkanonik yön"]
uci = [0.903, e7["ortak"]["topluluk"]["uci_test"]["macro_f1"], e7["ortak_kanonik"]["topluluk"]["uci_test"]["macro_f1"]]
ms = [e6["kalibrasyonsuz"]["macro_f1"], e7["ortak"]["topluluk"]["ms_test"]["macro_f1"],
      e7["ortak_kanonik"]["topluluk"]["ms_test"]["macro_f1"]]
fig, ax = plt.subplots(figsize=(7.5, 3.6))
x = np.arange(3)
b1 = ax.bar(x - 0.2, uci, 0.38, color=MAVI, label="UCI test (bel, Samsung)")
b2 = ax.bar(x + 0.2, ms, 0.38, color=TURUNCU, label="MotionSense test (cep, iPhone)", hatch="//", edgecolor="white")
ax.bar_label(b1, labels=[f"{v:.2f}" for v in uci], padding=3)
ax.bar_label(b2, labels=[f"{v:.2f}" for v in ms], padding=3)
ax.set_xticks(x, modeller)
ax.set_ylim(0, 1.28)
ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_ylabel("macro-F1 (hiç görülmemiş kişiler)")
ax.set_title("Başka bir telefonda ve yerleşimde genelleme", loc="left")
ax.legend(frameon=False, loc="upper left", ncol=2)
kaydet(fig, "m4_veri_setleri_arasi")


def cm_ciz(cm, siniflar, baslik, ad):
    cm = np.array(cm)[: len(siniflar), : len(siniflar)]
    oran = cm / cm.sum(1, keepdims=True).clip(1)
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.imshow(oran, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(siniflar)):
        for j in range(len(siniflar)):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=9,
                    color="white" if oran[i, j] > 0.6 else "#1b1b1a")
    ax.set_xticks(range(len(siniflar)), siniflar, rotation=30)
    ax.set_yticks(range(len(siniflar)), siniflar)
    ax.set_xlabel("tahmin")
    ax.set_ylabel("gerçek")
    ax.grid(False)
    ax.set_title(baslik, loc="left", fontsize=11)
    kaydet(fig, ad)


t = e7["ortak_kanonik"]["topluluk"]
cm_ciz(t["uci_test"]["cm"], KISA6, "Final model, UCI test", "m5_cm_uci")
cm_ciz(t["ms_test"]["cm"], KISA6[:5], "Final model, MotionSense test (iPhone)", "m6_cm_motionsense")

# 5) kişiselleştirme (E8)
e8_yol = R / "e8_kisisellestirme.json"
if e8_yol.exists():
    e8 = json.loads(e8_yol.read_text())
    fig, axes = plt.subplots(1, len(e8), figsize=(4.2 * len(e8), 3.6), sharey=True)
    basliklar = {"uci": "Yalnız UCI", "ortak": "UCI + iPhone", "kanonik": "UCI + iPhone, kanonik"}
    for ax, (tur, d) in zip(np.atleast_1d(axes), e8.items()):
        for r in d["kisiler"]:
            ax.plot([0, 1], [r["once_f1"], r["sonra_f1"]], color=GRI, lw=1, marker="o", ms=4)
        ax.plot([0, 1], [d["ozet"]["once_f1"], d["ozet"]["sonra_f1"]], color=TURUNCU, lw=3, marker="o", ms=7)
        ax.set_xticks([0, 1], ["önce", "sonra"])
        ax.set_xlim(-0.3, 1.3)
        ax.set_ylim(0, 1.02)
        ax.set_title(f"{basliklar[tur]}\n{d['ozet']['once_f1']:.2f} → {d['ozet']['sonra_f1']:.2f}", fontsize=10)
    np.atleast_1d(axes)[0].set_ylabel("macro-F1 (kişinin ayrı test oturumu)")
    fig.suptitle("Kişiselleştirme: 8 iPhone kullanıcısı, kişi başına ~4 dk etiketli veri", x=0.02, ha="left")
    kaydet(fig, "m7_kisisellestirme")

print("grafikler:", sorted(p.name for p in F.glob("*.png")))
