"""Demo için yeniden oynatma kaydı: MotionSense test kişisi 3'ün denemelerini canlı telefon biçiminde tek CSV'ye dizer.

Sınıfta merdiven olmadığı için merdiven sınıfları panelde bu kayıtla, "OYNATMA" etiketiyle gösterilir.
Kişi 3 bir TEST kişisidir; final model onu eğitimde görmemiştir.

    .venv/bin/python -m experiments.demo_kaydi
    .venv/bin/python -m app.server --oynat data/demo/motionsense_kisi3.csv
"""
import csv
from pathlib import Path

from src.datasets import MS_DIR, motionsense_ham

KISI = 3
# (deneme klasörü, etiket, saniye): yürü → merdiven çık → yürü → merdiven in → otur → ayakta
SIRA = [("wlk_7", "WALKING", 25), ("ups_3", "WALKING_UPSTAIRS", 30), ("wlk_8", "WALKING", 20),
        ("dws_1", "WALKING_DOWNSTAIRS", 30), ("sit_5", "SITTING", 30), ("std_6", "STANDING", 30)]
CIKTI = Path(__file__).resolve().parent.parent / "data" / "demo" / f"motionsense_kisi{KISI}.csv"


def main():
    CIKTI.parent.mkdir(parents=True, exist_ok=True)
    t0 = 0.0
    with open(CIKTI, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["session_id", "activity", "timestamp_ms", "ax", "ay", "az", "alpha", "beta", "gamma"])
        for klasor, etiket, sn in SIRA:
            ham = motionsense_ham(MS_DIR / klasor / f"sub_{KISI}.csv")[: sn * 50]
            for r in ham:
                w.writerow(["demo", etiket, round(t0 + r[0], 1)] + [round(float(v), 5) for v in r[1:]])
            t0 += len(ham) * 20.0
    print(CIKTI, f"{t0 / 1000:.0f} sn")


if __name__ == "__main__":
    main()
