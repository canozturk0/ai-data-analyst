# AI Data Analyst

CSV ve Excel dosyalarını temizlemek, görselleştirmek ve istatistiksel olarak analiz etmek için Türkçe bir Streamlit uygulaması. Veri profili, temizleme kaydı ve analizde kullanılan gözlem sayısı, sonuçların nasıl elde edildiğini gösterir.

## v0.5'i deneyin

| Ekran | Yapabilecekleriniz |
| --- | --- |
| Veri profili | İlk 30 satırı, sütun tiplerini, eksikleri, birebir tekrarları ve sayısal özeti inceleyin. |
| Temizleme | Metin boşluklarını ve sonsuz değerleri düzenleyin, tekrarları kaldırın, eksikleri koruyun, eksik satırları çıkarın veya sayısal medyanla doldurun. İşlem kaydını inceleyin ve sonucu CSV olarak indirin. |
| Görselleştirme | Temizlenmiş veride histogram, iki değişkenli saçılım veya kategori sıklığı grafiği oluşturun. |
| Hipotez testleri | Welch ve eşleştirilmiş t-testleriyle ortalama farkını, Pearson testiyle doğrusal korelasyonu inceleyin. p-değeri, etki büyüklüğü, güven aralığı ve gözlem sayılarını görün. |
| Regresyon | Tek açıklayıcı değişkenli doğrusal model kurun. Katsayıları, standart hataları, güven aralıklarını, eğim p-değerini, örneklem içi R² ve RMSE’yi, uyum doğrusunu ve artık grafiğini inceleyin. |
| Makine öğrenmesi | Hedefi ve girdileri seçin. Sınıflandırma veya regresyon modellerini aynı test kümesinde karşılaştırın ve karışıklık matrisini veya gerçek değer–tahmin grafiğini inceleyin. |
| PDF rapor | Veri profilini, temizleme kaydını ve geçerli analiz sonuçlarını PDF olarak indirin. |
| SQL ve Gemini | Temizlenmiş veri üzerinde salt okunur SQL çalıştırın veya Türkçe bir sorudan SQL üretin. Gemini’nin seçtiği kanıtları sorgu çıktısıyla doğrulatın. |

Uygulama açıldığında scikit-learn'ün [Diabetes veri seti](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) seçilidir. Veri seti 442 gözlem, 10 açıklayıcı değişken ve bir yıllık ilerleme ölçümünden oluşur. Örnek, scikit-learn paketinden ham ölçeğiyle yüklenir.

Kendi dosyanız için **Dosya yükle** seçeneğini kullanın. İlk satırda benzersiz sütun başlıkları olmalı. CSV dosyalarında ayırıcı ve ondalık işareti, XLSX dosyalarında Excel sayfası seçilebilir. Sınırlar dosya başına 15 MB, 100.000 satır, 100 sütun ve 1.000.000 hücredir. Sayısal özet ve grafikler sonlu değerleri kullanır. CSV içe aktarımında sütun tipi içerikten çıkarılır. Başında sıfır olan salt sayısal kimlikler sayı olarak okunabilir.

### İstatistiksel yöntem

Hipotez testleri iki yönlüdür. Her sonuç tek bir karşılaştırmaya ait p-değerini gösterir. Güven düzeyi %90, %95 veya %99 seçilebilir. Welch için grup sütununda 2–50 farklı etiket arasından iki grup seçilir. Cohen d, ortalama farkının birleştirilmiş örneklem standart sapmasına bölümüdür. Eşleştirilmiş t-testinde aynı satırdaki iki ölçüm eşleştirilir ve Cohen dᶻ için çift farklarının standart sapması kullanılır. Pearson testinde etki büyüklüğü r, güven aralığı Fisher dönüşümü ile bulunur.

Bu testler ve tek değişkenli regresyon, temizleme sonrası seçili sütunlardaki sonlu gözlemleri kullanır. Medyanla doldurma yapıldığında arayüz belirsizliğin düşük tahmin edilebileceğini belirtir. Regresyon, SciPy ile en küçük kareler yöntemini ve t tabanlı katsayı aralıklarını kullanır. R² ve RMSE, modelin kurulduğu örneklemde hesaplanır. Model grafiği en çok 3.000 nokta gösterir.

### Model karşılaştırması

**Makine öğrenmesi** sekmesinde hedef ve girdi sütunlarını seçip **Modelleri karşılaştır** düğmesine basın. **Örnek veri seti** menüsünde sınıflandırma için 178 gözlemli ve üç sınıflı [Wine](https://scikit-learn.org/1.8/modules/generated/sklearn.datasets.load_wine.html), regresyon için 442 gözlemli Diabetes hazırdır.

| Görev | Temel model | Karşılaştırılan modeller | Test ölçümleri |
| --- | --- | --- | --- |
| Sınıflandırma | Eğitim kümesinin çoğunluk sınıfı | Lojistik regresyon ve rastgele orman | Doğruluk, dengeli doğruluk, makro F1 |
| Regresyon | Eğitim hedefinin ortalaması | Ridge ve rastgele orman | MAE, RMSE, R² |

Varsayılan test oranı %20, rastgele tohum 42’dir. Modeller aynı bölmeyi kullanır ve sınıflandırmada sınıf oranları katmanlı bölmeyle korunur. Puanlar tek bir test bölmesine aittir. Zaman sıralı, kümelenmiş veya aynı birimden tekrarlı veriler için uygun bir bölme şeması ayrıca gerekir.

Makine öğrenmesi sekmesi seçili kaynak veriden başlar. Eksik veya sonsuz hedefli satırlar çıkarılır. Sayısal girdiler medyanla doldurulup ölçeklenir. Kategorik girdiler en sık değerle doldurulur ve tek-sıcak kodlanır. Kodlama, seyrek kategorileri birleştirerek her girdi için en çok 32 kategori kullanır. [Scikit-learn işlem hatları](https://scikit-learn.org/1.8/common_pitfalls.html#data-leakage) bu adımları yalnızca eğitim kümesinde öğrenir. Tarih sütunları için önce kullanılacak sayısal veya kategorik özellikleri oluşturun.

### SQL ve Gemini

**SQL yaz** modunda API anahtarı gerekmeksizin `veri` tablosunu sorgulayın. SQLite sütun adları **Tablo şeması** alanında görünür. Sorgu motoru tek bir `SELECT` veya özyinelemesiz `WITH` sorgusu çalıştırır. Yalnızca veri tablosuna erişilir. SQLite yetkilendiricisi yazma, şema işlemleri ve izin listesi dışındaki fonksiyonları engeller. Sonuç en çok 200 satır ve 256 KiB, SQLite sorgu süresi yaklaşık iki saniyeyle sınırlıdır.

**Türkçe soru sor** modunda bir [Gemini API anahtarı](https://ai.google.dev/gemini-api/docs/api-key) girin. Anahtarı `GEMINI_API_KEY` ortam değişkeni veya Streamlit sırrı olarak da ayarlayabilirsiniz. Varsayılan model `gemini-flash-latest` olup `GEMINI_MODEL` ile değiştirilebilir. Anahtarı kaynak koduna eklemeyin.

1. **SQL üret ve çalıştır** düğmesi soruyu ve sütun şemasını Gemini’ye gönderir. Üretilen SQL yerelde denetlenir, çalıştırılır ve sonuçla birlikte gösterilir.
2. **Sonucu Gemini ile yorumla ve doğrula** düğmesi en fazla ilk 20 sonuç satırını içeren bir önizlemeyi gönderir. Gemini bir hücreye veya sayısal en düşük/en yüksek değere referans verir. Uygulama satırı, sütunu, değeri ve gerekiyorsa uç değeri SQLite sonucuyla eşleştirir.
3. Ekrandaki ifadeler doğrulanan hücrelerden oluşturulur. En düşük ve en yüksek değer denetimi tam sonuç işlendiğinde yapılır. Doğrulama SQL çıktısına bağlıdır. Sorgunun soruyu doğru temsil edip etmediğini üretilen SQL üzerinden inceleyebilirsiniz.

#### Örnek Türkçe sorular

- Diabetes veri setinde cinsiyet koduna göre ortalama VKİ kaç?
- Wine veri setinde her sınıfta kaç gözlem var?

### PDF rapor

**PDF rapor** sekmesi veri profili, temizleme kaydı, betimsel istatistik ve ekrandaki hipotez testi ile regresyon sonuçlarını birleştirir. Güncel model karşılaştırması ve SQL sonucu çalıştırıldıysa rapora eklenir. SQL bölümünde ilk 25 satıra ve 8 sütuna kadar önizleme ile varsa doğrulanmış Gemini kanıtları yer alır.

## Yerel kurulum

Python 3.12 kullanın.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Windows PowerShell'de sanal ortamı `.\.venv\Scripts\Activate.ps1` ile etkinleştirin.

## Test

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Testler dosya okuma, temizleme, CSV çıktısı, istatistik ve model ölçümleri, SQLite yetkilendirmesi, Gemini yanıtlarının yerel doğrulaması ve Streamlit akışını kapsar. Gemini testlerinde HTTP yanıtları kontrollüdür. SQLite ve Streamlit akışları gerçek Diabetes ve Wine verisiyle çalışır. GitHub Actions yapılandırması push ve pull request sonrasında aynı paketi çalıştırır.

| Doğrulama | Veri | Referans sonuç |
| --- | --- | --- |
| Welch | Diabetes, `target` ortalaması, `sex` kodu 1 eksi 2, n = 235 ve 207 | Ortalama farkı −6,6454, p = 0,36744 |
| Pearson | Diabetes, `bmi` ve `target`, n = 442 | r = 0,58645, %95 GA [0,52172, 0,64447] |
| Doğrusal regresyon | Diabetes, `bmi` → `target`, n = 442 | scikit-learn ile aynı eğim 10,23313 ve R² 0,34392 |
| Eşleştirilmiş t-testi | R [Student’s Sleep](https://web.mit.edu/r/current/lib/R/library/datasets/html/sleep.html), aynı 10 kişinin birinci ve ikinci ölçümü | R örneğiyle aynı t = −4,0621 ve p = 0,002833 |

Eşleştirilmiş t-testi için [sayısal referans](https://personality-project.org/r/short_courses/aps-short.12.pdf#page=68) R çıktısını gösterir. SciPy arayüzleri [istatistik belgelerinde](https://docs.scipy.org/doc/scipy-1.17.0/reference/stats.html) listelenir.

### Gerçek veriyle model karşılaştırması

| Veri | Eğitim / test | Ölçüm | Temel model | Lojistik / Ridge | Rastgele orman |
| --- | ---: | --- | ---: | ---: | ---: |
| Wine | 142 / 36 | Makro F1 | 0,1867 | 0,9710 | 1,0000 |
| Diabetes | 353 / 89 | RMSE | 73,22 | 53,78 | 54,85 |

## Sürüm planı

| Aşama | Kapsam | Durum |
| --- | --- | --- |
| 1 | CSV/XLSX, profilleme, temizleme, betimsel istatistik, grafik | v0.1 |
| 2 | SciPy ile hipotez testleri, etki büyüklüğü, güven aralığı ve regresyon | v0.2 |
| 3 | Scikit-learn ile sınıflandırma, regresyon ve temel model karşılaştırması | v0.3 |
| 4 | Salt okunur SQLite, Gemini ile Türkçe soru ve sonuç doğrulama | v0.4 |
| 5 | PDF rapor ve Streamlit Community Cloud dağıtım yapılandırması | v0.5 |

Canlı Streamlit Cloud kurulumu için giriş dosyası `app.py`, Python sürümü 3.12. Yayın akışı [Streamlit dağıtım belgelerinde](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) açıklanır.

Streamlit Cloud’da **Create app** ekranında GitHub deponuzu, `main` dalını ve `app.py` giriş dosyasını seçin. Gelişmiş ayarlardan Python 3.12 sürümünü seçin. Rapor ve SQL dahil yerel özellikler için dağıtım sırrı gerekmez. Gemini anahtarı uygulamada girilebilir.

## İş analizi / Perakende iptal önceliği

**Perakende analizi** sekmesi, operasyon ekibinin önce hangi beş ürünün iptallerini inceleyeceğini gösterir. Analiz tüm kaynak dönemi (1 Aralık 2010–9 Aralık 2011) kapsar. Beş ürünün satış tutarı, iptal tutarı, fatura adetleri ve oranı gösterilir.

- Standart ürünler, 5 rakam ve en fazla 2 harften oluşan ürün kodlarıyla tanımlanır. Pozitif birim fiyatlı satırlar kullanılır.
- Brüt satış, iptal kodu taşımayan pozitif adetli satırların tutarıdır. İptal tutarı, `C` ile başlayan faturalardaki negatif adetli satırların mutlak tutarıdır. Oran, iptal tutarı / brüt satıştır.
- En az 30 ayrı satış faturası ve 5 ayrı iptal faturası bulunan ürünler karşılaştırılır. Bu grubun medyan iptal oranına ulaşan ürünler iptal tutarına göre sıralanır. Eşitlikte oran ve ürün kodu kullanılır. Eşikler inceleme kuralıdır.
- İptaller ilk satış faturasıyla eşleştirilmediği için oran %100’ü aşabilir. Veride iptal nedeni ve ürün maliyeti bulunmadığından sonuç bir inceleme sırası verir.

**Veri atfı** · Chen, D. (2015). *Online Retail*. UCI Machine Learning Repository. [DOI](https://doi.org/10.24432/C5BW33) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Uygulama kaynak işlem verisinin filtrelenmiş ve ürün bazında özetlenmiş bir CSV’sini içerir.

[Kaynak XLSX dosyasını](https://archive.ics.uci.edu/dataset/352/online+retail) indirip özeti yeniden oluşturabilirsiniz.

```bash
python scripts/build_retail_snapshot.py "Online Retail.xlsx"
```
