# OrientHAR: Yürüyüşle Yön Kalibrasyonu ve Kişiselleştirme ile Gerçek Zamanlı Akıllı Telefon Aktivite Tanıma

**Derin Öğrenme Dönem Projesi, teknik rapor** · Bireysel proje · Aralık 2026

**Hazırlayan:** Ahmet Yusuf Bursal · Öğrenci no: 24120205083 · Kod: https://github.com/bursal0/OrientHAR

## Özet

Akıllı telefonun ivmeölçer ve jiroskop sinyallerinden altı aktiviteyi tanıyan bir 1D-CNN geliştirdik ve iPhone'dan canlı veri alan gerçek zamanlı bir sistem kurduk. UCI HAR'da kişi bazlı, dürüst değerlendirmede ana model test setinde **%90,3 doğruluk / 0,903 macro-F1** aldı. Bu sonuç, aynı koşullarda raporlanan %89–95 aralığındadır. Hataların %62'sinin oturma ↔ ayakta karışmasından geldiğini, bunun da büyük ölçüde **telefonun takılış şeklinden** kaynaklandığını gösterdik: telefonu kişinin kendisi taktığı kayıtlarda bu ikilinin doğruluğu %86,7'den %73,5'e düşüyor. Bu bulgudan yola çıkarak **yürüyüş anlarından yerçekimi yönünü öğrenen bir kalibrasyon** önerdik; kalibrasyon UCI testinde doğruluğu %92,6'ya çıkardı (ek deney). UCI'de eğitilen modeli hiç görmediği bir iPhone veri setinde (MotionSense, telefon cepte) denediğimizde başarı **0,07 macro-F1'e çöktü**. İki veri setini **kanonik yöne kalibre ederek birlikte eğittiğimiz** final model ise UCI'deki başarıyı korurken (0,900) iPhone kullanıcılarında **0,913 macro-F1** aldı. Son olarak, kişi başına yaklaşık 4 dakikalık etiketli veriyle yapılan kişiselleştirme, 8 iPhone kullanıcısının ayrı test oturumlarında macro-F1'i 0,906'dan **0,944**'e (doğruluk %92,5 → %96,0) çıkardı; UCI'deki başarı yalnızca 2,6 puan geriledi.

## 1. Problem ve önemi

İnsan aktivite tanıma (HAR), giyilebilir ya da taşınabilir sensörlerin zaman serilerinden kişinin ne yaptığını sınıflandırma problemidir. Sağlık takibi, yaşlı bakımı ve kişisel asistanlar gibi alanlarda kamera gerektirmeden çalışması önemli bir avantajdır. Akıllı telefonlar ivmeölçer ve jiroskop taşıdığı için ek donanım gerektirmez.

**Görev:** 2,56 saniyelik (128 örnek, 50 Hz) 6 kanallı bir pencereyi altı aktiviteden birine eşlemek: yürüme, merdiven çıkma, merdiven inme, oturma, ayakta durma, uzanma.

**Araştırma soruları:**
1. Sıra bilgisini kullanan derin modeller (1D-CNN, CNN-LSTM), özet özellikli klasik bir modele (SVM) göre ne kazandırır?
2. Kontrollü koşullarda eğitilmiş model, başka bir telefonda ve yerleşimde ne kadar genelleşir?
3. Telefonun takılış yönünden kaynaklanan hatalar, etiketsiz bir yön kalibrasyonuyla ve az etiketli veriyle kişiselleştirmeyle ne ölçüde giderilebilir?

## 2. Veri setleri ve ön işleme

### 2.1 UCI HAR (ana veri seti)

30 gönüllü (19–48 yaş), belde Samsung Galaxy S II, 50 Hz, 10.299 pencere (%50 örtüşme). Resmî ayrım kişi bazlıdır: 21 kişi eğitim, 9 kişi test. Orijinal makaleye göre her kişi protokolü iki kez yapmıştır: **ilkinde telefon belin sol tarafına sabitlenmiş, ikincisinde kişi telefonu kendi istediği yere takmıştır** (Anguita ve ark., 2013). Bu ayrıntı hata analizimizde belirleyici oldu.

- **Kanallar:** `total_acc` (yerçekimi dahil ivme, g) ve `body_gyro` (rad/s), toplam 6 kanal. `body_acc` kullanılmadı: canlı sistemde 0,3 Hz'lik yerçekimi ayırma filtresini uygulamak gerekir ve duruş bilgisini taşıyan yerçekimi bileşeni silinir.
- **Veri analizi:** Eksik ya da sonsuz değer yok. Sınıflar dengeli (en az %13,7 merdiven inme, en çok %18,9 uzanma). Hareketli sınıflarda pencere içi oynama durağanlardan 20–40 kat fazla. Oturma ile ayakta durma yalnızca telefonun küçük bir eğim farkıyla (ortalama ~18°) ayrılıyor ve bu fark kişiden kişiye değişiyor.
- **Bölme:** Resmî 9 test kişisine projenin sonuna kadar dokunulmadı. Eğitimdeki 21 kişiden 5'i (3, 15, 16, 21, 22; seed 42) validation olarak ayrıldı. Kişi kesişimi `assert` ile kontrol edildi. Örtüşen pencereler nedeniyle satır bazlı rastgele bölme sızıntı yaratacağından kullanılmadı.
- **Standartlaştırma:** Kanal başına μ ve σ **yalnızca 16 eğitim kişisinden** hesaplandı; validation, test ve iPhone verisi aynı cetvelle dönüştürüldü. Pencere başına standartlaştırma, duruşu taşıyan yerçekimi bilgisini sileceği için bilinçli olarak kullanılmadı.

### 2.2 MotionSense (dış iPhone veri seti)

24 kişi, iPhone 6s **pantolonun ön cebinde**, 50 Hz, CoreMotion (gravity, userAcceleration, rotationRate). UCI'deki karşılığı olan 5 sınıf kullanıldı (koşu çıkarıldı, uzanma yok). Toplam 19.505 pencere. UCI'nin aksine sınıflar dengesizdir: yürüme %27,0, oturma %26,8, ayakta %24,2, merdiven çıkma %12,0, merdiven inme %10,0. Bu yüzden tüm karşılaştırmalarda macro-F1 kullanıldı. Kişi bazlı ayrım: test 8 kişi (3, 6, …, 24), validation 4 kişi (1, 8, 14, 20), eğitim 12 kişi.

**Önemli tasarım kararı:** MotionSense, canlı iPhone hattıyla **birebir aynı** dönüşümden geçirildi (`src/preprocess.py`): toplam ivme = gravity + userAcceleration, birim ve eksen kuralları, 100 Hz ara ızgara, median + 20 Hz Butterworth filtre, 50 Hz, pencereleme. Böylece bu veri seti, "başka bir iPhone'dan gelen canlı veri"nin vekili oldu.

### 2.3 Kendi iPhone verimiz (Aşama 0)

Safari DeviceMotion ile alınan kayıtlarla eksen ve işaret kuralları deneysel olarak doğrulandı: iOS'ta aşağı bakan eksen +g okur (UCI/Android kuralının tersi), `rotationRate` alpha→x, beta→y, gamma→z eşlenir. Bu, literatürdeki yaygın "alpha = z" varsayımından farklıdır ve yerçekiminin dönüş sırasında jiroskopla tutarlı kayması (R² = 0,74; en yakın alternatif 0,22) ile kanıtlandı. Gerçek örnekleme hızı ~59 Hz ölçüldü (Aşama 0 kayıtlarında ardışık örnek aralığının medyanı 17 ms); sistem 50 Hz'e yeniden örnekler. 100 ms'den uzun boşluk içeren pencereler atılır.

## 3. İlgili çalışmalar

| Yaklaşım | Güçlü yön | Sınırlama |
|---|---|---|
| Elle tasarlanmış özellikler + SVM (Anguita ve ark., 2013) | Küçük veriyle hızlı, açıklanabilir | Özellik tasarımı insan bilgisine bağlı; zamansal sırayı görmez |
| 1D-CNN (Ronao ve Cho, 2016: ham sinyalle %94,8) | Yerel desenleri öğrenir, az parametre | Görüş alanı mimariye bağlı |
| DeepConvLSTM (Ordóñez ve Roggen, 2016) | CNN + LSTM ile zamansal bağımlılık | Daha çok parametre ve hesap |
| Yönden bağımsız dönüşümler (Yurtman ve Barshan, 2017) | Sensör herhangi bir yönde takılabilir | Duruş ayrımı için gereken eğim bilgisini de siler |
| Çoklu veri seti ön eğitimi + az veriyle ince ayar (arXiv:2306.13735) | Veri setleri arası kaymayı azaltır | Yön farklarını ayrıca ele almaz |

**Değerlendirme dürüstlüğü:** Pencereleri rastgele bölen çalışmalar örtüşen pencereler nedeniyle başarıyı sistematik olarak abartır: k-fold değerlendirme ~10 puan, örtüşen pencerelerle ~16 puan şişirir (Dehghani ve ark.; Tello ve ark., "Too Good To Be True"). MotionSense için de rastgele bölmeyle %97–98, kişi bazlı bölmeyle ~%92–95 raporlanmaktadır. Bu çalışmada **tüm sonuçlar kişi bazlı** ölçülmüştür. UCI HAR'da eğitip MotionSense'te doğrudan test eden bir çalışmaya rastlamadık.

## 4. Yöntem

### 4.1 Modeller

| Model | Yapı | Parametre |
|---|---|---|
| **SVM** | Her kanaldan ortalama, std, min, maks, RMS (30 özellik) → StandardScaler → RBF SVM; C ve gamma 12 ayarlık ızgarada validation ile seçildi (C = 10) | 1217 destek vektörü |
| **1D-CNN (temel)** | 2 blok [Conv1d(k=5) → BN → ReLU → MaxPool(2)], 32/64 filtre → global ortalama → Dropout(0,2) → Linear | 11.878 |
| **CNN-LSTM** | Aynı 2 CNN bloğu → 32 adımlık dizi → LSTM(64) son gizli durum → Linear | 45.158 |
| **1D-CNN derin_k7 (ana model)** | 3 blok, 32/64/128 filtre, kernel 7. Görüş alanı ~1 sn, yani bir tam yürüme döngüsü | 74.470 |

**Mimari gerekçesi:** Pencere bir fotoğraf değil, zaman ekseni ve kanal ekseni olan bir dizidir. SVM'in özetleri sırayı göremez (128 anı karıştırmak özellikleri değiştirmez). CNN'in filtreleri zaman boyunca kayarak adım darbesi gibi yerel şekilleri bulur; derinleştikçe görüş alanı büyür. LSTM ise bu şekillerin sırasını hafızada tutar. Mimari aramasında, kapasiteyi artırmak (genişlik) değil **doğru zaman ölçeğine bakmak** (derinlik, 1 sn görüş alanı) kazandırdı.

### 4.2 Eğitim

CrossEntropyLoss, Adam (lr = 0,001), batch 64, en fazla 30 epoch, validation macro-F1 ile erken durdurma (sabır 5), gradyan kırpma (norm 1,0; LSTM'de gözlenen ani kayıp sıçramalarını önledi). Her model 3 seed ile (42, 7, 123) eğitildi; sonuçlar ortalama ± std ve 3 modelin olasılık ortalaması (topluluk) olarak raporlandı. Denenen ama seçilmeyenler: dropout 0,5, ±10° döndürme ve titreşimle veri çoğaltma, sabit epoch ile 21 kişilik final eğitim.

![Şekil 1](../results/figures/m8_egitim_egrisi.png)

**Şekil 1.** Ana modelin (derin_k7) eğitim süreci, 3 seed. Train kaybı düzenli düşerken validation kaybı 3. epoch'tan sonra yükseliyor; validation macro-F1 ise 0,90–0,94 bandında kalıyor. Model doğru sınıfı bulmaya devam edip olasılıklarında aşırı emin hale geliyor; erken durdurma bu yüzden kayba değil macro-F1'e bakıyor ve 3, 4 ve 14. epoch'ları seçiyor (Colab eğitimindekiyle aynı epoch'lar). Eğriler `experiments/uci_egri_ve_hata.py` ile aynı tarifle Mac'te yeniden eğitilerek çizildi; raporlanan test sonuçları Colab'da eğitilen ve repoda duran modellere aittir. Temel CNN ve CNN-LSTM'in eğrileri Colab not defterindedir.

### 4.3 Yürüyüşle yön kalibrasyonu (önerdiğimiz yöntem)

İnsan yürürken dik durur. Telefon nasıl takılmış olursa olsun, yürüme pencerelerinin ortalama yerçekimi yönü "bu kişinin dik duruşu"dur. Bu yönü, eğitim setindeki yürümenin ortalama yönüne (g_ref = [0,984, −0,168, −0,060]) çeviren en küçük döndürme (Rodrigues formülü) bulunur ve aynı kayıttaki **tüm** pencerelere, ivme ve jiroskoba birlikte uygulanır. Etiket gerektirmez: canlıda yürüme anları modelin kendi tahmininden (olasılık ≥ 0,7) yakalanır.

### 4.4 Kanonik yönde ortak eğitim (final model)

UCI (bel) ve MotionSense (cep) pencereleri kayıt bazında kanonik yöne döndürülüp birlikte eğitildi. Eğitimde döndürme gerçek yürüme etiketleriyle, validation ve testte ise kalibrasyonsuz ortak modelin yürüme tahminleriyle yapıldı; bu, canlı sistemin çalışma biçiminin aynısıdır. Model seçimi iki veri setinin validation macro-F1 ortalamasıyla yapıldı.

### 4.5 Kişiselleştirme

Her MotionSense test kullanıcısı için kısa kayıt denemeleri (A oturumu, aktivite başına ~30 sn–1 dk) uyarlama, **ayrı** uzun denemeler (C oturumu) test olarak kullanıldı. Hangi katmanların güncelleneceği (yalnızca son katman / tüm ağ), öğrenme hızı ve epoch sayısı yalnızca 4 validation kullanıcısında seçildi. Cetvel sabit tutuldu; dondurulan BatchNorm katmanları değerlendirme modunda bırakıldı.

### 4.6 Canlı sistem

iPhone Safari sensörü okur ve 200 ms'de bir WebSocket ile Mac'e gönderir. Mac'teki FastAPI sunucusu her 1,28 saniyede son 2,56 saniyeyi aynı ön işlemeden geçirip tahmin eder (3 modelin topluluğu, ~2 ms). Yürüme anlarında kalibrasyon güncellenir; kalibrasyon oluşunca kanonik model devreye girer. Panel bağlantı durumunu, gerçek örnekleme hızını, sinyali, 6 sınıf skorunu ve kalibrasyon durumunu gösterir; bağlantı koparsa eski tahmini canlı gibi göstermez. Etiketli kişisel kayıt (A/B/C oturumları) ve kayıtlı veriyi "OYNATMA" etiketiyle yeniden oynatma modu vardır. Her açılışta rastgele bir erişim anahtarı üretilir.

## 5. Sonuçlar

### 5.1 UCI HAR test (9 kişi, 2947 pencere, tek seferlik değerlendirme)

| Model | Val macro-F1 | **Test macro-F1** (topluluk) | Test accuracy |
|---|---|---|---|
| SVM | 0,838 (deterministik) | 0,816 (tek model) | 0,820 |
| 1D-CNN temel | 0,919 ± 0,006 | 0,888 | 0,888 |
| CNN-LSTM | 0,912 ± 0,003 | 0,888 | 0,889 |
| **1D-CNN derin_k7** | **0,929 ± 0,001** | **0,903** | **0,903** |
| derin_k7 + yürüyüş kalibrasyonu (ek deney) | 0,959* | 0,925 | 0,926 |

CNN satırlarında validation değeri 3 seed'in ortalama ± std'sidir. \* Topluluk modelinin kalibrasyonlu validation macro-F1'i. Kalibrasyon fikri kısmen test hata analizinden doğduğu için ana sonuç olarak değil, ek deney olarak raporlanmıştır; yöntemde test'e göre ayarlanmış parametre yoktur.

- **Sıra bilgisinin değeri:** Testte SVM'in en büyük hatası olan yürüme → merdiven çıkma karışması 114 pencereden ana modelde 1'e indi; yürüme recall'u 0,667 → 0,927 (Şekil 2). Validation'da da aynı tablo görülüyor (84 → 2).
- **CNN-LSTM:** 3,8 kat parametreyle CNN'e anlamlı bir üstünlük sağlamadı (fark seed'ler arası oynama düzeyinde) ve sınıf bazında daha değişken davrandı. Tek seed'lik ilk denemede oturma sınıfında üstün görünmesi, 3 seed'de tersine döndü.
- **Validation iyimserliği:** Validation'da 5 kişiden 1'i, testte 9 kişiden 4'ü oturma/ayakta'da ciddi sorunluydu; ~3 puanlık düşüş buradan geliyor.

![Şekil 2](../results/figures/m9_cm_uci_test.png)

**Şekil 2.** UCI test hata matrisleri (9 kişi, 2947 pencere). Sıra bilgisini kullanan CNN, SVM'in yürüme ↔ merdiven karışmalarını büyük ölçüde gideriyor; kalan hatanın çoğu oturma ↔ ayakta hücrelerinde (83 + 95).

### 5.2 Hata analizi: oturma ↔ ayakta

Ana modelin test hatalarının %62'si (287 hatanın 178'i) bu ikilide (Şekil 2). Diğer 4 sınıfta doğruluk %95,6; oturma ve ayakta tek sınıf sayılsa 5 sınıflı doğruluk %96,3 olurdu.

| | 1. kayıt (telefon belin solunda sabit) | 2. kayıt (telefonu kişi taktı) |
|---|---|---|
| Kalibrasyonsuz | %86,7 | %73,5 |
| Yürüyüş kalibrasyonu | %89,0 | %82,8 |

En uç örnekte (test kişisi 10) model 1. kayıtta iki sınıfı %100 doğru, 2. kayıtta **tamamen ters** tahmin ediyor. Kalibrasyon 9 test kişisinden 5'inde belirgin düzeltme yaptı, 2'sinde bozdu (kişi 12: %100 → %92, kişi 20: %90,6 → %79,9); kişi 10'u düzeltemedi, çünkü yerçekimi tek bir referans verir ve telefonun kendi ekseni etrafındaki dönüşünü belirleyemez. Bazı kişilerde hata telefon sabitken de sürüyor; bu, kişisel duruş farkına işaret ediyor.

![Şekil 3](../results/figures/m3_takis_kalibrasyon.png)

**Şekil 3.** Oturma/ayakta doğruluğu, UCI'nin iki kaydında: telefon sabitken ve kişi kendisi taktığında, kalibrasyonsuz ve kalibrasyonlu.

### 5.3 Başka bir telefonda ve yerleşimde genelleme (MotionSense, 8 test kişisi)

| Model | UCI test macro-F1 | **MotionSense test macro-F1** | MotionSense acc |
|---|---|---|---|
| Yalnız UCI | 0,903 | 0,074 | 0,074 |
| Yalnız UCI + gerçek etiketli kalibrasyon (üst sınır) | | 0,297 | 0,293 |
| UCI + MotionSense ortak eğitim | 0,890 | 0,858 | 0,879 |
| **UCI + MotionSense, kanonik yön (final)** | **0,900** | **0,913** | **0,933** |

UCI'de eğitilen model, cepteki iPhone verisinde neredeyse tamamen çöktü. Cep uylukta olduğu için yerleşim beldekinden çok farklıdır (MotionSense'te pencere içi dönüş hızı UCI'nin ~3 katı). Literatürde de ince ayar yapılmayan veri setleri arası denemelerde F1'in ~0,16'ya düştüğü raporlanmıştır. Kanonik yönde ortak eğitim, UCI başarısını korurken iPhone kullanıcılarında 0,913 macro-F1 sağladı; aynı veriyle kalibrasyonsuz eğitime göre +5,5 puan.

![Şekil 4](../results/figures/m4_veri_setleri_arasi.png)

**Şekil 4.** Hiç görülmemiş kişilerde macro-F1: UCI (bel, Samsung) ve MotionSense (cep, iPhone) test setleri.

### 5.4 Kişiselleştirme (8 iPhone kullanıcısı, ayrı test oturumları)

Kişi başına uyarlama verisi: 148–236 pencere (~3–5 dk, ayrı kayıt denemeleri). Test: aynı kişinin 561–734 penceresi, tamamen ayrı uzun denemeler. Ayarlar 4 validation kullanıcısında seçildi.

| Temel model | Seçilen ayar | Önce macro-F1 | **Sonra macro-F1** | Önce → sonra acc | UCI test macro-F1 (unutma) |
|---|---|---|---|---|---|
| Yalnız UCI | tüm ağ, lr 1e-3, 15 epoch | 0,076 | 0,838 | %9,3 → %87,2 | 0,903 → **0,130** |
| UCI + MotionSense | tüm ağ, lr 1e-3, 5 epoch | 0,843 | 0,928 | %86,2 → %95,0 | 0,890 → 0,432 |
| **Kanonik ortak (final)** | **yalnız son katman**, lr 1e-3, 5 epoch | **0,906** | **0,944** | **%92,5 → %96,0** | **0,900 → 0,874** |

- **Kişiselleştirme çok güçlü ama bedelsiz değil:** Yalnız UCI'de eğitilmiş modelde 4 dakikalık veri, çökmüş başarıyı 0,08'den 0,84'e çıkarıyor. Ancak tüm ağ güncellendiği için model UCI'yi neredeyse tamamen unutuyor (**yıkıcı unutma**).
- **Final modelde** temel zaten iyi olduğu için yalnızca son katmanı güncellemek yetiyor: kazanç +3,8 puan, unutma yalnızca 2,6 puan. 8 kişinin 5'inde iyileşme, 3'ünde değişim yok (en büyük düşüş 0,001), anlamlı kötüleşme yok. En büyük kazançlar kişi 21 (0,84 → 0,96) ve kişi 24'te (0,88 → 0,98); başlangıçta en zayıf olan kişi 9 (0,79) ise değişmedi. Bu kişinin hatası son katmanla düzeltilemeyecek kadar derindeki özelliklerden geliyor olabilir.
- **Sonuç:** Kalibrasyon + kanonik ortak eğitim genel bir modeli yeni bir telefona taşır; kişiselleştirme ise kalan kişisel farkı kapatır. İkisi rakip değil, tamamlayıcıdır.

![Şekil 5](../results/figures/m7_kisisellestirme.png)

**Şekil 5.** Kişiselleştirme öncesi ve sonrası, MotionSense'in 8 test kullanıcısı.

### 5.5 Hız ve boyut

| Model | Boyut | Tahmin süresi (1 pencere, Mac CPU) |
|---|---|---|
| SVM | 388 KB | 1,3 ms |
| 1D-CNN derin_k7, 3 model topluluğu | 3 × ~300 KB | ~1 ms (canlı hatta ön işleme dahil ~2 ms) |

Pencereler 1280 ms'de bir geldiği için çıkarım süresi kritik değildir.

## 6. Demo

Canlı demoda iPhone belin sol önüne yatay takılır (güç düğmesi üstte, ekran dışarı); Mac paneli projeksiyonda gösterilir. Ayakta durma, oturma ve yürüme canlı gösterilir; birkaç adım yürüyünce kalibrasyonun devreye girmesi panelde izlenir. Sınıfta merdiven olmadığı için merdiven sınıfları, MotionSense test kişisi 3'ün 165 saniyelik kaydıyla (yürü → merdiven çık → yürü → merdiven in → otur → ayakta; `experiments/demo_kaydi.py`, `data/demo/`) panelde "OYNATMA" etiketiyle ve gerçek etiketle birlikte yeniden oynatılır. Final model bu kişiyi eğitimde görmemiştir. Okul ağına bağımlı olmamak için Mac, iPhone'un kişisel erişim noktasına bağlanır.

## 7. Sınırlamalar

- Kendi iPhone'umla (iPhone 18 Pro Max, bel) etiketli kişisel kayıt (A/B/C) ve kişiselleştirme bu çalışmada yapılmadı; sistem buna hazırdır (telefonda kayıt modu, `src/adapt.py`, sunucuda `--kisisel`). Kişiselleştirmenin etkisi MotionSense'in 8 kullanıcısında, ayrı test oturumlarıyla gösterilmiştir. MotionSense'te telefon belde değil cepte olduğu için bu kullanıcılar canlı demodaki yerleşimle birebir aynı değildir.
- Kalibrasyon fikri kısmen test hata analizinden doğmuştur; bu yüzden UCI'deki kalibrasyon sonucu ek deney olarak raporlanmıştır.
- Validation 5 kişilik olduğu için küçük farklar (< 1 puan) güvenilir değildir; bu nedenle 3 seed kullanılmış ve farklar std ile birlikte yorumlanmıştır.
- Softmax skorları kalibre edilmiş güven değeri değildir. Paneldeki "son 3 pencere" yumuşatması yalnızca gösterim katmanıdır; raporlanan tüm metrikler ham model çıktısına aittir.
- Yön kalibrasyonu yerçekimine dayandığı için telefonun dik eksen etrafındaki dönüşünü (yaw) belirleyemez; ikinci bir referans (yürüme yönü, manyetometre) sonraki adımdır.

## 8. Sonuç

Sıra bilgisini kullanan 1D-CNN, özet özellikli SVM'e göre özellikle yürüme ile merdiveni ayırmada büyük kazanç sağladı. LSTM eklemek bu veri ve pencere boyunda ek fayda getirmedi; doğru zaman ölçeğine bakan daha derin bir CNN daha iyi oldu. Kalan hataların ana kaynağının model değil **telefonun takılış şekli** olduğunu veriyle gösterdik ve bunu, etiket gerektirmeyen yürüyüş tabanlı yön kalibrasyonu ve kanonik yönde çoklu veri seti eğitimiyle ele aldık. Final model hem UCI'de hem hiç görmediği iPhone kullanıcılarında 0,90'ın üzerinde macro-F1 alıyor ve gerçek zamanlı bir sistemde çalışıyor.

## 9. Tekrar üretilebilirlik

Kod, deneyler ve eğitilmiş modeller repodadır (bkz. README). UCI aşaması Colab not defterinde (`notebooks/02_modeller_dlP.ipynb`), MotionSense deneyleri, ortak eğitim ve kişiselleştirme Mac'te (`experiments/e6–e8`) yapılmıştır. Eğitim eğrileri ve test hata matrisleri `experiments/uci_egri_ve_hata.py`, rapor grafikleri `experiments/grafikler.py`, demo oynatma kaydı `experiments/demo_kaydi.py` ile yeniden üretilir. Tüm bölmeler kişi bazlıdır ve seed'ler sabittir; `pytest` ile 11 test (ön işleme, Mac–Colab tahmin eşliği, canlı hat, sunucu uçtan uca, veri seti dönüşümü) çalıştırılabilir.

## Kaynaklar

1. D. Anguita, A. Ghio, L. Oneto, X. Parra, J. L. Reyes-Ortiz. A Public Domain Dataset for Human Activity Recognition Using Smartphones. ESANN 2013.
2. M. Malekzadeh, R. G. Clegg, A. Cavallaro, H. Haddadi. Mobile Sensor Data Anonymization. IoTDI 2019.
3. F. J. Ordóñez, D. Roggen. Deep Convolutional and LSTM Recurrent Neural Networks for Multimodal Wearable Activity Recognition. Sensors 16(1):115, 2016.
4. C. A. Ronao, S.-B. Cho. Human activity recognition with smartphone sensors using deep learning neural networks. Expert Systems with Applications, 2016.
5. A. Yurtman, B. Barshan. Activity Recognition Invariant to Sensor Orientation with Wearable Motion Sensors. Sensors 17(8):1838, 2017.
6. A. Dehghani ve ark. Subject Cross Validation in Human Activity Recognition. arXiv:1904.02666.
7. R. Tello ve ark. Too Good To Be True: performance overestimation in (re)current practices for Human Activity Recognition. arXiv:2310.11950.
8. Combining Public Human Activity Recognition Datasets to Mitigate Labeled Data Scarcity. arXiv:2306.13735.
9. J. Brownlee. 1D CNN / RNN models for human activity recognition (eğitim yazıları, UCI HAR ham sinyal karşılaştırması).
