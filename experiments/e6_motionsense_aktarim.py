"""E6: UCI'de eğitilmiş ana modeli (derin_k7, 3 seed topluluğu) hiç görmediği MotionSense iPhone verisinde dener."""
from experiments.ortak import KISA, kaydet, kisi_kalibre, olc
from src import datasets as ds
from src.inference import Topluluk


def main():
    X, y, s, _ = ds.motionsense()
    m = Topluluk()
    P0 = m.olasilik(X)
    p0 = P0.argmax(1)
    sinif5 = range(5)
    sonuc = {"kalibrasyonsuz": olc(y, p0, sinif5)}
    yurume_tahmin = (p0 == 0) & (P0[:, 0] >= 0.7)
    sonuc["kalibre_gercekci"] = olc(y, m.olasilik(kisi_kalibre(X, s, yurume_tahmin)).argmax(1), sinif5)
    sonuc["kalibre_ust_sinir"] = olc(y, m.olasilik(kisi_kalibre(X, s, y == 0)).argmax(1), sinif5)
    sonuc["not"] = "MotionSense: iPhone 6s ön cepte, 24 kişi, jog hariç 5 sınıf; model UCI'de (bel) eğitildi, yeniden eğitim yok"
    kaydet("e6_motionsense_aktarim", sonuc)
    for ad in ("kalibrasyonsuz", "kalibre_gercekci", "kalibre_ust_sinir"):
        r = sonuc[ad]
        print(f"{ad:20s} acc {r['acc']:.3f}  macro-F1 {r['macro_f1']:.3f}  ", {k: round(v, 2) for k, v in r["sinif_f1"].items()})
    print("kalibrasyonsuz confusion (satır gerçek):")
    for k, satir in enumerate(sonuc["kalibrasyonsuz"]["cm"][:5]):
        print(f"  {KISA[k]:7s}", satir)
    print("gerçekçi kalibrasyon confusion:")
    for k, satir in enumerate(sonuc["kalibre_gercekci"]["cm"][:5]):
        print(f"  {KISA[k]:7s}", satir)


if __name__ == "__main__":
    main()
