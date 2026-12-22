# Gaussian Naive Bayes ile Kalp Hastalığı Sınıflandırması

## Öğrenci bilgileri

- Ad Soyad: **Berat Doğangönül**
- Ders: Operasyonel Yapay Zeka

## Amaç ve algoritma

Kaggle Heart Disease veri setindeki özelliklerden kalp hastalığı durumunu (No/Yes) tahmin eden ikili sınıflandırma örneğidir. Gaussian Naive Bayes (GaussianNB), sınıfların olasılıklarını özelliklerin sınıfa koşullu normal dağılımları üzerinden tahmin eder. Özelliklerin sınıf verildiğinde bağımsız olduğunu varsayar. Bu varsayım ve kategorik göstergelere normal dağılım uygulanması sınırlılıklardır.

## Veri seti

[Heart Disease — Kaggle](https://www.kaggle.com/datasets/oktayrdeki/heart-disease/data)

- 10.000 kayıt, 21 sütun; hedef: Heart Disease Status.
- Hastalık yok (0): 8.000, hastalık var (1): 2.000.
- %80 eğitim (8.000), %20 test (2.000); sınıf oranları korunur.
- Kategoriler 0/1 sütunlarına dönüştürülür; eksik kategoriler ayrı göstergelerle temsil edilir.
- Eksik sayısal değerler yalnızca eğitim verisinden hesaplanan medyanlarla doldurulur.

## Model parametreleri

| Parametre | Değer | Açıklama |
|---|---|---|
| priors | [0.5, 0.5] | İki sınıfa eşit önsel olasılık verir. |
| var_smoothing | 1e-9 | Sayısal kararlılık için varyanslara küçük bir düzeltme ekler. |

Model parametreleri `model_params`, metrikler `model_metrics` sözlüğünde saklanır.

## Test sonuçları

| Metrik | Sonuç |
|---|---:|
| Accuracy | %20,95 |
| Precision | %20,04 |
| Recall | %98,75 |
| F1 Score | %33,32 |

2.000 test kaydının karışıklık matrisi (satırlar gerçek, sütunlar tahmin; sınıf sırası 0, 1):

| | Tahmin 0 | Tahmin 1 |
|---|---:|---:|
| Gerçek 0 | 24 | 1.576 |
| Gerçek 1 | 5 | 395 |

Model 1.971 kaydı hastalık var olarak tahmin etmiştir. Recall yüksek görünmesine rağmen yanlış pozitifler çok fazladır; doğruluk düşüktür. Modelin güvenilirliği bu testte gösterilememiştir. Tıbbi teşhis için uygun değildir; yalnızca eğitim amaçlıdır.

## Çalıştırma

### Spyder / yerel Python

1. Kaggle'dan heart_disease.csv dosyasını indirin.
2. CSV'yi Berat_Dogangonul_Kalp_Hastaligi.py ile aynı klasöre yerleştirin.
3. Gerekiyorsa Python ortamınızda `python -m pip install -r requirements.txt` komutunu çalıştırın.
4. Spyder'da Python dosyasını açın ve F5 ile çalıştırın.

### Google Colab

1. Heart_Disease_GaussianNB.ipynb dosyasını Google Colab'da açın.
2. Kod hücresini çalıştırın ve heart_disease.csv dosyasını seçin.
3. Parametreleri ve dört model metriğini konsolda inceleyin.

Her iki sürüm de yorum satırı dahil 20 satırdır. Yerel Python çalıştırması ile Colab dosya yüklemesi benzetilerek yapılan testte aynı sonuçlar alınmıştır. Spyder ve Colab arayüzleri doğrudan test edilmemiştir. Veri seti pakete eklenmemiştir; yukarıdaki Kaggle bağlantısından temin edilebilir.

## Dosyalar

- Berat_Dogangonul_Kalp_Hastaligi.py: Spyder/yerel Python sürümü.
- Heart_Disease_GaussianNB.ipynb: Colab sürümü.
- requirements.txt: Test edilen Python kütüphanesi sürümleri.
- Test_Sonuclari.txt: Gerçek test çıktısı.
- README.md: Proje açıklaması ve kullanım adımları.

## Kodun hızlı anlatımı

- 2-6: Kütüphaneleri içe aktarır.
- 7-9: CSV'yi okur, girdileri ve hedefi ayırır.
- 10: Eğitim ve test verilerini ayırır.
- 11-14: Kategorileri sayısallaştırır, sütunları eşitler ve eksikleri doldurur.
- 15-17: Parametreleri saklar, GaussianNB modelini eğitir ve tahmin üretir.
- 18-20: Dört performans metriğini hesaplar ve ekrana yazdırır.
