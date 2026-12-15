<div align="center">

# OrientHAR

**Yürüyüşle yön kalibrasyonu ve kişiselleştirme ile gerçek zamanlı akıllı telefon aktivite tanıma**

*Real-time human activity recognition from a live iPhone stream, with walking-based orientation calibration and few-shot personalization*

<img src="https://img.shields.io/badge/PyTorch-1D--CNN-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch">
<img src="https://img.shields.io/badge/FastAPI-WebSocket-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI">
<img src="https://img.shields.io/badge/iPhone-Safari_DeviceMotion-111111?style=for-the-badge&logo=apple&logoColor=white" alt="iPhone">
<img src="https://img.shields.io/badge/tests-11_passing-2A9D8F?style=for-the-badge" alt="tests">

<img src="docs/img/panel.png" width="100%" alt="OrientHAR canlı panel: kayıttan oynatılan iPhone verisinde merdiven çıkma tahmini">

<sub>Canlı panel (eğitimde hiç görülmemiş MotionSense test kişisinin iPhone kaydı yeniden oynatılıyor): yürüyüşten yön kalibrasyonu aktif, model merdiven çıkmayı %95 ile tanıyor; geçmiş şeridinde model ile gerçek etiket yan yana.</sub>

| UCI HAR test | iPhone (cep) test, 8 yeni kişi | + kişiselleştirme (~4 dk veri) |
|:---:|:---:|:---:|
| **F1 0,900** | **F1 0,913** | **F1 0,944** |

</div>

---

**Ahmet Yusuf Bursal** · 24120205083 · Derin Öğrenme dönem projesi (bireysel). Akıllı telefonun ivmeölçer ve jiroskop sinyallerinden altı aktiviteyi (yürüme, merdiven çıkma, merdiven inme, oturma, ayakta durma, uzanma) tanıyan bir 1D-CNN; iPhone'dan canlı veri alan bir sunucu ve panel; telefonun takılış yönü değiştiğinde modeli düzelten yürüyüş tabanlı yön kalibrasyonu ve az veriyle kişiselleştirme deneyleri.

> Model telefonda değil, Mac'te çalışır: iPhone Safari sensör verisini WebSocket ile gönderir (uzaktan gerçek zamanlı çıkarım).

## Sonuçlar

Tüm sonuçlar **kişi bazlı** ayrımla (test kişileri eğitimde hiç yok), 3 seed'in topluluğu olarak verilmiştir. Ayrıntı: [docs/teknik_rapor.md](docs/teknik_rapor.md).

| Deney | Sonuç (macro-F1) |
|---|---|
| UCI HAR test (9 kişi): SVM / CNN / CNN-LSTM / **CNN derin_k7** | 0,816 / 0,888 / 0,888 / **0,903** (acc %90,3) |
| UCI test + yürüyüş yön kalibrasyonu (ek deney) | 0,925 |
| UCI modeli → MotionSense iPhone (cep), yeniden eğitimsiz | 0,074 |
| **Final model** (UCI + MotionSense, kanonik yön): UCI test / iPhone test (8 kişi) | **0,900 / 0,913** |
| Final model + kişiselleştirme (~4 dk veri, 8 iPhone kullanıcısı, ayrı test oturumu) | 0,906 → **0,944** (acc %96,0) |

![Veri setleri arası genelleme](results/figures/m4_veri_setleri_arasi.png)
![Kişiselleştirme](results/figures/m7_kisisellestirme.png)

## Canlı sistem

<table>
<tr>
<td width="34%" valign="top"><img src="docs/img/telefon.png" width="100%" alt="OrientHAR telefon sayfası: sensör çalışıyor, tahmin merdiven çıkma, kayıt açık"></td>
<td valign="top">

**iPhone (Safari):** sensörü okur, 200 ms'lik paketlerle Mac'e yollar; modelin tahminini, kalibrasyon durumunu ve son ~30 saniyenin tahmin şeridini gösterir. Büyük etiket düğmeleri ve süre sayaçlı kayıt (T/A/B/C oturumları) ile kişisel veri telefondan toplanır.

**Mac paneli:**
- tahmin, softmax güven halkası, son 3 pencerenin yumuşatılmış tahmini, oynatmada gerçek etiketle ✓/✗
- sınıf olasılıkları ve son ~1 dakikanın tahmin geçmişi (model ↔ gerçek)
- modele giren 2,56 sn'lik ivme ve jiroskop penceresi
- örnekleme hızı, paket gecikmesi, eksik ölçüm, model süresi
- yön kalibrasyonu (10 yürüme penceresi) ve etiketli kayıt; kısayollar `1`–`6` etiket, `R` kayıt

Arayüz koyu/açık temaya uyar, değişen değerler yumuşak geçişle çizilir (azaltılmış hareket ayarına uyar).

</td>
</tr>
</table>

## Klasör yapısı

```
app/            canlı sistem: server.py (FastAPI + WebSocket), static/ (telefon ve panel sayfaları), stage0_server.py (Aşama 0 sensör testi)
src/            preprocess.py (iPhone → UCI biçimi, 50 Hz, pencereleme, kalibrasyon), models.py, inference.py,
                canli.py (canlı işleme çekirdeği), datasets.py (UCI HAR ve MotionSense yükleyiciler), train.py
experiments/    uci_egri_ve_hata.py (eğitim eğrileri, test hata matrisleri), e6_motionsense_aktarim.py,
                e7_ortak_egitim.py, e8_kisisellestirme.py, grafikler.py, demo_kaydi.py, ortak.py
data/demo/      motionsense_kisi3.csv: demo için yeniden oynatma kaydı (MotionSense test kişisi 3)
notebooks/      02_modeller_dlP.ipynb: Colab'da yapılan veri analizi, SVM, CNN, CNN-LSTM, arama, test ve kalibrasyon ek deneyi (26 hücre; yalnızca Colab'da çalışır)
artifacts/      eğitilmiş modeller (derin_k7_s*.pt: UCI ana model; v2/: UCI+MotionSense ortak modeller) ve cetveller
results/        deney sonuçları (JSON) ve grafikler
tests/          birim ve uçtan uca testler (pytest)
docs/           teknik_rapor.md ve .pdf, sunum PDF'i (OrientHAR_sunum.pdf) ve kaynağı (sunum/), README görselleri
```

## Kurulum

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Veri setleri repoya dahil değildir (`data/` .gitignore'da). İndirme:

- **UCI HAR** (Anguita ve ark., 2013): https://archive.ics.uci.edu/dataset/240 → `data/external/uci/UCI HAR Dataset/`
- **MotionSense** (Malekzadeh ve ark., 2019), `A_DeviceMotion_data.zip`: https://github.com/mmalekzadeh/motion-sense → `data/external/motionsense/A_DeviceMotion_data/`

## Çalıştırma

```bash
.venv/bin/python -m pytest -q tests                  # testler (veri setleri yoksa 1 test atlanır)
.venv/bin/python -m experiments.uci_egri_ve_hata     # ana modelin eğitim eğrileri ve UCI test hata matrisleri
.venv/bin/python -m experiments.e6_motionsense_aktarim # UCI modeli → MotionSense (yeniden eğitim yok)
.venv/bin/python -m experiments.e7_ortak_egitim        # UCI + MotionSense ortak eğitim (3 seed)
.venv/bin/python -m experiments.e8_kisisellestirme     # az veriyle kişiselleştirme
.venv/bin/python -m experiments.grafikler              # rapor grafikleri → results/figures
.venv/bin/python -m experiments.demo_kaydi             # demo oynatma kaydı → data/demo/
.venv/bin/python -m src.adapt                          # kendi A/C kayıtlarınla kişiselleştirme
.venv/bin/python -m app.server                         # canlı sistem; terminalde iPhone ve panel adresleri yazar
.venv/bin/python -m app.server --oynat data/demo/motionsense_kisi3.csv  # kayıtlı veriyi yeniden oynatma (panelde OYNATMA yazar)
```

Canlı sunucu macOS'ta çalışacak şekilde yazıldı (yerel IP ve sertifika için `ipconfig` ve `openssl` kullanır). iPhone ve Mac aynı ağda olmalı (okulda en güvenlisi iPhone'un Kişisel Erişim Noktası). Telefon belin sol önüne yatay takılır: güç düğmesi üstte, ekran dışarı.

## Bilinen sınırlamalar

- UCI'de hataların %62'si oturma ↔ ayakta karışması; ana kaynak telefonun takılış şekli ve kişisel duruş farkı.
- Yürüyüş kalibrasyonu yerçekimi yönünü düzeltir ama telefonun kendi ekseni etrafındaki dönüşünü belirleyemez.
- MotionSense'te telefon cepte, canlı demoda belde; kişiselleştirme sonuçları bu farkla yorumlanmalı.
- Softmax skorları kalibre edilmiş güven değildir; paneldeki yumuşatma yalnızca gösterim katmanıdır.
- Kendi iPhone'umla etiketli kişiselleştirme yapılmadı; sistem hazır: `src/adapt.py` (A oturumu ile uyarlama, C oturumu ile ölçüm) → `app.server --kisisel`. Raporlanan kişiselleştirme sonuçları MotionSense'in 8 test kullanıcısına ait.

## Kaynaklar

- D. Anguita, A. Ghio, L. Oneto, X. Parra, J. L. Reyes-Ortiz. *A Public Domain Dataset for Human Activity Recognition Using Smartphones.* ESANN 2013. (UCI HAR; atıf zorunlu, ticari kullanım yasak)
- M. Malekzadeh, R. G. Clegg, A. Cavallaro, H. Haddadi. *Mobile Sensor Data Anonymization.* IoTDI 2019. (MotionSense; MIT lisansı)
- F. J. Ordóñez, D. Roggen. *Deep Convolutional and LSTM Recurrent Neural Networks for Multimodal Wearable Activity Recognition.* Sensors 16(1), 2016.
- C. A. Ronao, S.-B. Cho. *Human activity recognition with smartphone sensors using deep learning neural networks.* Expert Systems with Applications, 2016.
- A. Yurtman, B. Barshan. *Activity Recognition Invariant to Sensor Orientation with Wearable Motion Sensors.* Sensors 17(8), 2017.
- A. Dehghani ve ark. *A Quantitative Comparison of Overlapping and Non-Overlapping Sliding Windows / Subject Cross Validation in Human Activity Recognition.* arXiv:1904.02666.
- R. Tello ve ark. *Too Good To Be True: performance overestimation in (re)current practices for Human Activity Recognition.* arXiv:2310.11950.
- *Combining Public Human Activity Recognition Datasets to Mitigate Labeled Data Scarcity.* arXiv:2306.13735.

## Sunum

Sunum: [docs/OrientHAR_sunum.pdf](docs/OrientHAR_sunum.pdf) (10 slayt). Kaynağı `docs/sunum/` altında; konuşma notları her slaytın `<aside>` bölümünde. Teknik rapor: [docs/teknik_rapor.md](docs/teknik_rapor.md) ([PDF](docs/teknik_rapor.pdf)).
