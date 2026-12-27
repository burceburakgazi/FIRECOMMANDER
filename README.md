# FIRECOMMANDER

Ertesi gün orman yangını yayılımını tahmin eden ve bu tahmine göre söndürme ekiplerini dağıtan bir karar destek prototipi (mezuniyet projesi).

```
Uydu ve hava verisi (gün t)  →  U-Net tahmini (gün t+1)  →  bölge riski  →  ekip dağıtımı  →  dashboard
```

## Sonuçlar

### Test kümesi (`test.zarr`, 1689 karo)

Temiz ayrımla eğitilen 5 modelin ortalaması, eşiği ve kalibrasyonu dondurulduktan sonra, projede daha önce **hiç kullanılmamış** bu kümede **bir kez** ölçülmüştür (`src/49_test_eval.py`, `outputs/final_test/`). Projenin rapor edilecek asıl sonucu budur.

| Yöntem | Dice | Precision | Recall |
|---|---|---|---|
| **U-Net ortalaması** | **%42,3** (%95 güven aralığı 40,9–43,7; AP 0,374) | %38,9 | %46,3 |
| Bugünkü yangını kopyalamak (persistence) | %30,9 | %35,7 | %27,3 |

Ekip dağıtımı (ertesi gün yangın olan 1487 karo, gerçek yangın bilinseydi yapılacak dağıtıma oran):

| Yöntem | 3 ekip | 5 ekip | 10 ekip |
|---|---|---|---|
| **U-Net tahmini** | **%76,0** | **%78,9** | **%86,0** |
| Bugünkü yangın + 2 km çevresi | %67,9 | %70,0 | %74,8 |
| Bugünkü yangın | %68,0 | %68,7 | %69,6 |
| Rastgele bölgeler | %20,4 | %26,2 | %41,0 |

**Örtüşme denetimi:** test karolarının %97'si, modellerin kullandığı bir karoyla ortak arazi içerir; ancak hiçbirinde aynı tarihli eş yoktur ve hiçbirinin cevabı bir eğitim etiketinde bulunmaz (ertesi gün yangını bir eğitim girdisinde görünen karo oranı %0,2). Yani sonuç **yeni günler** için geçerlidir, yeni bölgeler için değil.

### İkinci küme (`eval.zarr`, 1877 karo)

Aynı dondurulmuş modeller bu kümede de bir kez ölçülmüştür.

| Yöntem | Dice | Precision | Recall |
|---|---|---|---|
| **U-Net ortalaması** | **%36,4** (%95 güven aralığı 35,2–37,6) | %37,2 | %35,6 |
| Bugünkü yangını kopyalamak (persistence) | %21,7 | %26,1 | %18,7 |

Ekip dağıtımı (ertesi gün yangın olan 1673 karo, gerçek yangın bilinseydi yapılacak dağıtıma oran):

| Yöntem | 3 ekip | 5 ekip | 10 ekip |
|---|---|---|---|
| **U-Net tahmini** | **%74,8** | **%78,3** | **%85,6** |
| Bugünkü yangın + 2 km çevresi | %63,8 | %65,6 | %69,5 |
| Bugünkü yangın | %62,0 | %62,9 | %64,2 |
| Rastgele bölgeler | %21,2 | %26,9 | %41,6 |

`eval.zarr` daha önce eski modeller ve temel yöntemler için de kullanılmıştır, yani hiç görülmemiş bir küme değildir. Yeni modellerde bu kümeye bakılarak hiçbir seçim yapılmamıştır.

Aşağıdaki sayılar **temiz geliştirme kümesinde** (1512 karo) ölçülmüştür. Model deneyleri bu kümede karşılaştırıldığı için değerler iyimser olabilir.

### Yangın tahmini (piksel Dice)

| Yöntem | Dice |
|---|---|
| 5 U-Net modelinin ortalaması | **%44,0** |
| Tek U-Net (5 seed ortalaması ± std) | %43,5 ± 0,36 |
| Bugünkü yangını kopyalamak (persistence) | %29,4 |

### Ekip dağıtımı

Gerçek ertesi gün yangını bilinseydi yapılacak dağıtıma oran (ertesi gün yangın olan 1318 karo):

| Yöntem | 3 ekip | 5 ekip | 10 ekip |
|---|---|---|---|
| **U-Net tahmini** | **%79,9** | **%83,6** | **%90,8** |
| Bugünkü yangın + 2 km çevresi | %69,8 | %73,5 | %78,2 |
| Bugünkü yangın | %68,2 | %69,7 | %71,5 |
| Rastgele bölgeler | %19,6 | %25,3 | %40,2 |

## Veri

[Next Day Wildfire Spread](https://arxiv.org/abs/2112.02447) (NDWS, Huot vd.): 64×64 km'lik karolar, piksel başına 1 km². Modelin 12 girdisi: bugünkü yangın maskesi, NDVI, yükseklik, ERC, PDSI, nüfus, yağış, özgül nem, rüzgâr yönü ve hızı, en düşük ve en yüksek sıcaklık.

Ham veri depoda yoktur. Kaynaklar:

- [Hugging Face, Zarr biçimi](https://huggingface.co/datasets/TheRootOf3/next-day-wildfire-spread/tree/main/data) (CC BY 4.0): `train.zarr.zip` (1,3 GB), `eval.zarr.zip` (141 MB) ve `test.zarr.zip` (132 MB)
- [Kaggle, özgün sürüm](https://www.kaggle.com/datasets/fantineh/next-day-wildfire-spread)
- [Makale (Google Research)](https://research.google/pubs/next-day-wildfire-spread-a-machine-learning-dataset-to-predict-wildfire-spreading-from-remote-sensing-data/)

Hugging Face dosyaları indirilip açılır ve `data/raw/ndws/train.zarr` (14979 karo) ile `data/raw/ndws/eval.zarr` (1877 karo) ve `data/raw/ndws/test.zarr` (1689 karo) olacak şekilde yerleştirilir.

## Kurulum

Python 3.11 ve CUDA destekli bir GPU gerekir (eğitim için zorunlu; RTX 4060 Laptop ile denendi). Komutlar proje klasöründe, PowerShell'de çalıştırılır.

```powershell
python -m venv .venv
```

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.12.0 --index-url https://download.pytorch.org/whl/cu130
```

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Çalıştırma

Model ağırlıkları (`.pth`) depoda yoktur, önce eğitilmeleri gerekir. Temiz veri ayrımı (`outputs/clean_split/split_v1.npz`) depoda hazırdır.

**1. Referans modelleri eğit** (5 seed, seed başına yaklaşık 5 dakika):

```powershell
foreach ($seed in 42..46) { .\.venv\Scripts\python.exe src\40_train_clean.py --seed $seed }
```

**2. Model ortalamasını ölç:**

```powershell
.\.venv\Scripts\python.exe src\42_ensemble_clean.py
```

**3. Ekip dağıtımını hesapla:**

```powershell
.\.venv\Scripts\python.exe src\41_allocation.py
```

**4. Dashboard'u aç** (yalnızca bu bilgisayardan erişilir, `http://localhost:8501`):

```powershell
.\.venv\Scripts\python.exe -m streamlit run src\43_dashboard.py
```

Operasyon sekmesindeki **"Neden bu bölge?"** bölümü, seçilen bölgenin riskine hangi girdilerin etki ettiğini gösterir: her girdi tek tek eğitim ortalamasıyla (bugünkü yangın: "yangın yok") değiştirilir ve beklenen yangın alanındaki fark ölçülür. Bu, modelin davranışını anlatır, neden-sonuç kanıtı değildir; girdiler birbiriyle ilişkili olduğu için etkiler toplanınca toplam riski vermez.

Dashboard'da üç sekme vardır: **Operasyon** (risk haritası, ekip yerleşimi, gerçek sonuçla karşılaştırma), **Veri katmanları** (12 girdinin haritaları) ve **Model başarısı** (karşılaştırma grafikleri, deneyler, eğitim eğrileri).

## Yöntem

### Temiz veri ayrımı

NDWS eğitim kümesinde aynı güne ait kaydırılmış (örtüşen) karolar ve ardışık günler bulunur. Karoları rastgele bölmek, test etiketlerinin bir kısmını eğitime sızdırır. İlk geliştirme kümesinde karoların %39,8'inin aynı tarihli bir komşusu eğitimdeydi ve bu karolarda skor belirgin biçimde yüksekti (%51,7'ye karşı %40,2).

`src/39_clean_split.py` birbiriyle bağlantılı karoları gruplar ve her grubu tek bir kümeye koyar. Yeni ayrımda aynı tarihli eşi eğitimde olan geliştirme karosu yoktur.

### Model

32-64-128-256 kanallı U-Net; BCE + Dice kaybı (yangın pikseli ağırlığı 3), AdamW, OneCycleLR, EMA. Karar eşiği ayrı bir küme üzerinde seçilir.

### Ekip dağıtımı

Her karo 4×4 = 16 bölgeye ayrılır. Model skorları gerçek yangın sıklığına kalibre edilir (isotonic regression) ve bölge başına beklenen yangın alanı hesaplanır. Ekipler en yüksek marjinal faydaya göre yerleştirilir: bölge başına en fazla 3 ekip, faydalar 0,50 / 0,25 / 0,10. Bu yapıda açgözlü (greedy) çözüm en iyi çözümdür; CP-SAT ile 100 karoda doğrulanır.

### Ekip faydaları ne kadar önemli?

0,50 / 0,25 / 0,10 değerleri varsayımdır. `src/47_benefit_sensitivity.py` karşılaştırmayı başka değerlerle tekrarlar (geliştirme kümesi; sonuçlar `outputs/allocation/sensitivity/`). Altı adlandırılmış senaryo "azalma yok"tan (1/1/1) "çok güçlü azalma"ya (0,80 / 0,08 / 0,01) uzanır; ayrıca rastgele 500 fayda üçlüsü denenmiştir. Sayılar, gerçek yangını bilen dağıtımın yüzdesidir.

| Ekip | U-Net (altı senaryo) | U-Net'in "bugün + 2 piksel" kuralına üstünlüğü (500 rastgele üçlü, puan) |
|---|---|---|
| 3 | %73,1 – %86,6 | +6,1 – +12,8 |
| 5 | %78,1 – %91,3 | +8,7 – +13,3 |
| 10 | %88,6 – %95,1 | +11,7 – +13,6 |

- **Sıralama değişmiyor:** denenen her değerde U-Net tahminiyle dağıtım, bugünkü yangına göre dağıtımdan iyidir.
- **Mutlak skor değişiyor:** tek bir yüzde verirken hangi faydaların varsayıldığı belirtilmelidir.
- **Yanlış varsayımın bedeli:** plan 0,50 / 0,25 / 0,10 ile yapılıp gerçekte faydalar hiç azalmıyorsa, doğru değerlerle yapılan plana göre kayıp 3 / 5 / 10 ekipte 10,6 / 9,1 / 6,7 puandır. Bu, denenen senaryoların en kötüsüdür; faydaların gerçek değerini ölçmek bu yüzden önemlidir.

### Nüfusa duyarlı dağıtım

İsteğe bağlı ayar: yanan bir pikselin değeri `1 + güç × log10(1 + kişi/km²)` sayılır (`src/46_population.py`). Geliştirme kümesinde, güç = 1 ile:

| Ekip | Kapsanan nüfus (yalnızca alan → nüfus ağırlıklı) | Kazancın %95 güven aralığı (puan) | Alan skoru değişimi |
|---|---|---|---|
| 3 | %70,5 → %74,0 | +0,8 – +6,7 | −1,1 puan |
| 5 | %78,8 → %79,8 | +0,1 – +2,3 | −0,9 puan |
| 10 | %89,3 → %89,5 | 0,0 – +0,3 | −0,3 puan |

Etki yalnızca ekip az olduğunda anlamlıdır: yanan piksellerin yalnızca %16'sında kayıtlı nüfus vardır. Nüfus ağırlıklı skorda (alan × değer) bu kural, yalnızca alana göre dağıtımı **geçmemektedir** (10 ekipte %90,2'ye karşı %90,4); kazanç yalnızca kapsanan nüfustadır. Ağırlık bir politika tercihidir, ölçülmüş bir zarar modeli değildir. Altyapı verisi yoktur.

### Modellerin ayrışması belirsizlik gösteriyor mu?

`src/48_uncertainty.py`, 5 modelin birbirinden ayrıştığı yerlerde hatanın da büyüyüp büyümediğini ölçer. Ayrışma ve hata, tahmin edilen olasılıkla birlikte arttığı için karşılaştırma her zaman benzer tahminli gruplar içinde yapılır (geliştirme kümesi; `outputs/allocation/uncertainty/`).

| Düzey | Çok ayrışan yarı | Az ayrışan yarı | Sonuç |
|---|---|---|---|
| Piksel (karesel hata) | 0,0064 | 0,0066 | ilişki yok |
| Bölge (alan hatası, km²) | 1,83 | 1,62 | zayıf ilişki |
| Karo (ekip dağıtımında kaçan fayda) | %14,5 | %8,5 | belirgin ilişki |

Bu yüzden piksel düzeyinde bir belirsizlik haritası **eklenmemiştir**: olasılığın kendisinden fazlasını söylemezdi. Geniş olasılık gruplarıyla yapılan ilk ölçüm ilişki varmış gibi görünüyordu; gruplar daraltılınca kayboldu. Modellerin ekipleri farklı yerleştirmesi ise, benzer yangın büyüklüğündeki karolar içinde bile, dağıtımın daha kötü sonuç vereceğinin işaretidir.

Dashboard'daki **Model uyumu** kartı bunu gösterir: 5 modelin her biri ekipleri tek başına yerleştirseydi, ortalama planla aynı yere gidecek ekiplerin payı. 10 ekip ve nüfus önceliği 0 iken uyum %94'ün altındaysa (geliştirme karolarının alt üçte biri) uyarı gösterilir; eşik başka ayarlar için ölçülmediğinden onlarda uyarı yoktur. Uyum bir doğruluk yüzdesi değildir: modeller birlikte de yanılabilir.

## Denenen ve işe yaramayanlar

Tek seed (42). Referans ortalaması %43,5 ± 0,36.

| Deney | Dice |
|---|---|
| Tüm eğitim verisi (6000 yerine 12447 karo) | %43,5 |
| İki kat geniş model | %43,3 |
| Güçlü weight decay (0,1) | %43,1 |
| Ek girdiler (yangına uzaklık, eğim, rüzgâr bileşenleri) | %43,1 |
| Artık bağlantılı + dikkat kapılı U-Net | %43,1 |
| 4 hava kanalını çıkarmak | %43,0 |
| Rastgele kaydırma ile veri artırma | %42,9 |
| Yangın pikseli ağırlığı 1 | %42,9 |
| Yarı genişlikte model | %42,7 |
| Focal + Dice kaybı | %41,9 |
| Çevirme ile veri artırma | %41,8 |
| 11 farklı modelin ortalaması | %43,9 |

## Sınırlar

- **Kümeler arası fark:** Dice geliştirme kümesinde %44,0, `test.zarr`'da %42,3, `eval.zarr`'da %36,4'tür. Persistence da `eval.zarr`'da belirgin biçimde düşük olduğu için (%21,7; diğerlerinde %29,4 ve %30,9) bu küme daha zor görünmektedir, ancak farkın nedeni tam olarak açıklanamamıştır.
- **Önceki eğitim:** eski (sızıntılı) ayrımla eğitilen 5 modelin ortalaması `eval.zarr` üzerinde %34,2 Dice vermişti. Kayıtlar `outputs/final_eval/` altındadır.
- **Ekip faydaları** varsayımdır, ölçülmüş bir söndürme etkisi değildir. Ulaşım süresi, arazi ve ekip tipi modellenmez.
- **Yeni bölgeler:** test karolarının çoğu eğitimde görülen arazileri içerir; modelin hiç görmediği bir bölgedeki başarısı ölçülmemiştir.
- **Coğrafya:** NDWS yalnızca ABD verisidir. Model başka bölgelere (ör. Muğla) doğrulanmadan uygulanamaz.
- **Zaman:** tahmin yalnızca bir gün sonrası içindir.

## Depo yapısı

| Dosyalar (`src/`) | İçerik |
|---|---|
| `01`–`07` | İlk çalışma: Muğla 2021 FIRMS verisi ve ekip dağıtımı |
| `08`–`18` | NDWS incelemesi, veri yükleyici, ilk U-Net ve temel yöntemler |
| `19`–`36` | U-Net sürümleri (V1–V5), hata analizi ve veri ayrımı denetimi |
| `37` | Eski modellerin `eval.zarr` değerlendirmesi (depoda olmayan ağırlıkları gerektirir) |
| `38`–`39` | Sızıntı teşhisi ve temiz veri ayrımı |
| `40`, `42`, `44` | Eğitim, model ortalaması, alternatif mimari |
| `41`, `43` | Ekip dağıtımı ve dashboard |
| `46` | Nüfusa duyarlı ekip dağıtımı |
| `47` | Ekip faydası varsayımlarına duyarlılık testi |
| `48` | Model ayrışması ile hata ilişkisi |
| `45` | Temiz modellerin `eval.zarr` üzerinde tek seferlik ölçümü (`outputs/final_eval_clean/`) |
| `49` | `test.zarr` üzerinde tek seferlik ölçüm ve örtüşme denetimi (`outputs/final_test/`) |
