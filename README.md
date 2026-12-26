<h1 align="center">💳 Kredi Kartı Dolandırıcılık Tespiti</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11">
  <img src="https://img.shields.io/badge/Flask-3.1.0-000000?style=for-the-badge&logo=flask&logoColor=white" alt="Flask 3.1.0">
  <img src="https://img.shields.io/badge/scikit--learn-1.5.2-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn 1.5.2">
  <img src="https://img.shields.io/badge/Docker-destekli-2496ED?style=for-the-badge&logo=docker&logoColor=white" alt="Docker destekli">
</p>

<p align="center">
  Kredi kartı işlemlerini üç makine öğrenmesi modeliyle değerlendiren ve şüpheli olanları işaretleyen web uygulaması
</p>

<p align="center">
  <a href="https://credit-card-fraud-detection-gtyp.onrender.com"><b>🌐 Canlı site</b></a> ·
  <a href="rapor/makale.pdf"><b>📄 Makale</b></a> ·
  <a href="#-kurulum-ve-çalıştırma"><b>🚀 Kurulum</b></a>
</p>

<p align="center">
  <img src="ProjeArayuzu.png" alt="FraudGuard arayüzü: tahmin sonucu, üç modelin kararı ve model performansları" width="850">
</p>

## 📑 İçindekiler

- [✨ Özellikler](#-özellikler)
- [🧰 Kullanılan Teknolojiler](#-kullanılan-teknolojiler)
- [🚨 Problem](#-problem)
- [👥 Hedef Kullanıcı](#-hedef-kullanıcı)
- [🎯 Proje Amacı](#-proje-amacı)
- [📌 Kapsam](#-kapsam)
- [🚫 Kapsam Dışı](#-kapsam-dışı)
- [📊 Veri Seti](#-veri-seti)
- [📈 Model Performansları](#-model-performansları)
- [🚀 Kurulum ve Çalıştırma](#-kurulum-ve-çalıştırma)
- [🔌 API](#-api)
- [🧪 Testler](#-testler)
- [🗂 Klasör Yapısı](#-klasör-yapısı)
- [📄 Proje Raporu](#-proje-raporu)
- [📐 Proje Diyagramları ve Uygulama İşleyişi](#-proje-diyagramları-ve-uygulama-i̇şleyişi)
- [📚 Literatür](#-literatür)
- [🤝 Ekip ve Roller](#-ekip-ve-roller)

---

## ✨ Özellikler
* **Üç modelin kararı:** Logistic Regression, Decision Tree ve Random Forest sonuçları yan yana gösterilir; nihai kararı Random Forest verir.
* **Karar eşiği ayarı:** Eşik değiştirildiğinde yakalanan dolandırıcılık ve yanlış alarm sayılarının nasıl değiştiği görülür.
* **Hazır örnekler:** Modelin eğitimde görmediği gerçek işlemler tek tıkla denenir.
* **Kendi değerleriniz:** Değerler elle girilebilir veya veri setinden kopyalanan bir satır yapıştırılabilir.
* **REST API:** Aynı tahmin hizmetine JSON ile erişilebilir.

---

## 🧰 Kullanılan Teknolojiler

| Teknoloji | Projedeki görevi |
|:---|:---|
| **Python 3.11** | Uygulamanın ve model kodunun yazıldığı dil |
| **pandas** ve **NumPy** | Veri setinin okunması ve sayısal işlemler |
| **scikit-learn** | Ön işleme, üç modelin eğitilmesi ve metriklerin hesaplanması |
| **imbalanced-learn** | SMOTE ile eğitim verisindeki sınıf dengesizliğinin giderilmesi |
| **joblib** | Eğitilmiş modellerin dosyaya kaydedilmesi ve yüklenmesi |
| **Flask** | Web sayfasının ve REST API'nin sunulması |
| **HTML, CSS ve JavaScript** | Web arayüzü; ek bir arayüz kütüphanesi kullanılmaz |
| **Gunicorn** | Uygulamanın yayın ortamında çalıştırılması |
| **Docker** | Uygulamanın her ortamda aynı şekilde çalışması için paketlenmesi |
| **Render** | Canlı sitenin barındırılması |
| **pytest**, **Postman** ve **Java** | Kodun ve yayındaki API'nin test edilmesi |
| **GitHub Actions** | pytest ve Postman testlerinin otomatik çalıştırılması |
| **LaTeX (IEEEtran)** | Makalenin ve diyagramların hazırlanması |

---

## 🚨 Problem
Günümüzde dijital bankacılık ve online alışverişlerin artmasıyla birlikte finansal dolandırıcılık vakaları da hızla artmaktadır. Kredi kartı sahiplerinin bilgileri dışında yapılan hileli işlemler hem bireysel kullanıcılar hem de finansal kurumlar için büyük maddi kayıplara ve güvenlik açıklarına yol açmaktadır. Manuel olarak milyonlarca işlemi anlık incelemek imkansızdır; bu durum otomatik ve hızlı bir tespit mekanizmasına duyulan ihtiyacı ortaya koymaktadır.

---

## 👥 Hedef Kullanıcı
* Bankalar ve finansal kuruluşların risk yönetimi ve güvenlik birimleri

* E-ticaret platformlarının sahtekarlık önleme ekipleri

* Kredi kartı kullanıcılarının güvenliğini sağlamakla sorumlu yazılım sistemleri

---

## 🎯 Proje Amacı
Bu projenin amacı, gerçekleştirilen bir finansal işlemin şüpheli olup olmadığını makine öğrenmesi algoritmaları kullanarak otomatik olarak tespit edebilen, güvenilir ve modüler bir yazılım altyapısı geliştirmektir. Projede Logistic Regression, Decision Tree ve Random Forest yöntemleri kullanılarak modellerin başarımları karşılaştırılmıştır.

---

## 📌 Kapsam
* ✅ Kaggle üzerindeki Credit Card Fraud Dataset veri setinin incelenmesi ve veri analizi yapılması

* ✅ Dengesiz veri seti problemi için gerekli ön işleme adımlarının uygulanması

* ✅ Logistic Regression, Decision Tree ve Random Forest modellerinin eğitilmesi ve test edilmesi

* ✅ Model performanslarının sadece Accuracy metriğiyle değil de Precision, Recall, F1-Score ve ROC-AUC metrikleriyle değerlendirilmesi

* ✅ Modellerin her biriyle uygulamalar yapılıp performanslarının ve başarı oranlarının karşılaştırılması, raporlanması

* ✅ Modüler bir yazılım mimarisi (src/, scripts/, data/) oluşturulması

---

## 🚫 Kapsam Dışı
* ❌ Derin öğrenme (Deep Learning / Neural Networks) veya XGBoost, LightGBM gibi ileri düzey topluluk (ensemble) algoritmalarının bu aşamada projeye dahil edilmesi

* ❌ Banka sistemleriyle gerçek zamanlı entegrasyon yapılması

---

## 📊 Veri Seti
* [Kaggle Credit Card Fraud Detection Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

Veri seti, Avrupalı kart sahiplerinin Eylül 2013'te iki gün içinde yaptığı 284.807 işlemi içerir. Bunların yalnızca 492'si (%0,17) dolandırıcılıktır.

| Sütun | Anlamı |
|:---|:---|
| `Time` | Veri setindeki ilk işlemden itibaren geçen süre (saniye) |
| `V1`–`V28` | Gizlilik nedeniyle PCA ile dönüştürülmüş özellikler |
| `Amount` | İşlem tutarı |
| `Class` | Hedef değişken: 0 normal, 1 dolandırıcılık |

---

## 📈 Model Performansları
Üç model aynı eğitim/test ayrımıyla (%80 / %20) eğitilmiş ve 56.962 işlemlik test seti üzerinde ölçülmüştür. Sınıf dengesizliği, yalnızca eğitim verisine uygulanan SMOTE yöntemiyle giderilmiştir. Her sütundaki en iyi değer kalın yazılmıştır.

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|:---|:---:|:---:|:---:|:---:|:---:|
| Logistic Regression | %97,41 | %5,78 | **%91,84** | %10,88 | **%97,08** |
| Decision Tree | %98,97 | %12,42 | %82,65 | %21,60 | %90,45 |
| Random Forest | **%99,95** | **%87,10** | %82,65 | **%84,82** | %96,81 |

* 🏆 **Random Forest**, en yüksek F1-Score ve Precision değerlerine sahiptir ve uygulamada kullanılan modeldir. Dolandırıcılıkların %82,65'ini yakalar ve şüpheli dediği işlemlerin %87,10'u gerçekten dolandırıcılıktır.

* 🔍 **Logistic Regression**, dolandırıcılıkların en büyük kısmını (%91,84) yakalar; ancak Precision değeri %5,78 olduğu için çok sayıda normal işlemi de şüpheli gösterir.

* ⚖️ Veri seti dengesiz olduğu için Accuracy tek başına yanıltıcıdır; Precision, Recall ve F1-Score birlikte değerlendirilmelidir.

---

## 🚀 Kurulum ve Çalıştırma

### 🌐 Kurulumsuz kullanım (web arayüzü)
Uygulamayı kurulum yapmadan doğrudan tarayıcıdan kullanabilirsiniz:

**👉 [Web arayüzünü açın](https://credit-card-fraud-detection-gtyp.onrender.com)**

> [!NOTE]
> Site ücretsiz sunucuda çalıştığı için bir süre kullanılmadığında uyku moduna geçer. İlk açılış bir dakika kadar sürebilir.

### 🛠 Kendi bilgisayarınızda çalıştırma

**Gereksinimler:** Python 3.11 ve Git

### 📥 1. Projeyi indirin
```bash
git clone https://github.com/kerem-vi/Credit-Card-Fraud-Detection.git
cd Credit-Card-Fraud-Detection
```

### 🐍 2. Sanal ortam oluşturun
macOS / Linux:
```bash
python3.11 -m venv .venv
source .venv/bin/activate
```
Windows (PowerShell):
```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```

### 📦 3. Bağımlılıkları kurun ve uygulamayı başlatın
```bash
pip install -r requirements.txt
python app.py
```
Tarayıcıda http://127.0.0.1:5000 adresini açın.

> [!TIP]
> Eğitilmiş model repoda bulunduğu için veri setini indirmeniz gerekmez.

### 🧠 Modeli yeniden eğitme (isteğe bağlı)
Kaggle'dan indirdiğiniz `creditcard.csv` dosyasını `data/` klasörüne koyun:
```bash
python -m scripts.train
```

### 🐳 Docker ile çalıştırma (isteğe bağlı)
```bash
docker build -t fraud-detection .
docker run --rm -p 10000:10000 fraud-detection
```
Adres: http://localhost:10000

---

## 🔌 API

| Adres | Yöntem | Görevi |
|:---|:---:|:---|
| `/api/predict` | POST | İşlemi değerlendirir |
| `/api/health` | GET | Servisin ve modelin hazır olup olmadığını bildirir |

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"Time": 1200, "Amount": 149.99}'
```

Örnek yanıt (olasılıklar yüzde cinsindendir):
```json
{
  "is_fraud": false,
  "label": "Normal işlem",
  "probability": 0.0,
  "models": {
    "logistic_regression": { "is_fraud": false, "probability": 6.29 },
    "decision_tree": { "is_fraud": false, "probability": 0.0 },
    "random_forest": { "is_fraud": false, "probability": 0.0 }
  }
}
```

> [!NOTE]
> Gönderilmeyen alanlar 0 kabul edilir. Gerçek bir işlemi değerlendirmek için `V1`–`V28` değerlerini de gönderin. Geçersiz veri 400, modelin hazır olmaması 503 hatası döndürür.

---

## 🧪 Testler

[![Python Tests](https://github.com/kerem-vi/Credit-Card-Fraud-Detection/actions/workflows/python-tests.yml/badge.svg?branch=main)](https://github.com/kerem-vi/Credit-Card-Fraud-Detection/actions/workflows/python-tests.yml)
[![Postman API Tests](https://github.com/kerem-vi/Credit-Card-Fraud-Detection/actions/workflows/postman.yml/badge.svg?branch=main)](https://github.com/kerem-vi/Credit-Card-Fraud-Detection/actions/workflows/postman.yml)

| Test | Neyi kontrol eder? | Ne zaman çalışır? |
|:---|:---|:---|
| **pytest** | Sayfa, form ve API; SMOTE'un yalnızca eğitim verisine uygulanması; README tablosunun kayıtlı metriklerle aynı olması | Her push'ta |
| **Postman** | Yayındaki sitenin gerçek işlemleri doğru sınıflandırması | `main` dalına her push'ta |
| **Java** | Yayındaki sitenin API yanıtları | Elle |

Python testlerini kendi bilgisayarınızda çalıştırmak için (veri seti gerekmez):
```bash
pip install -r requirements-dev.txt
pytest
```

---

## 🗂 Klasör Yapısı
```text
├── app.py              Flask uygulaması ve API
├── src/                Model kodu ve hazır örnekler
├── scripts/train.py    Modeli komut satırından eğitir
├── models/             Eğitilmiş model ve kayıtlı metrikler
├── data/               Veri seti buraya konur (repoda yer almaz)
├── templates/, static/ Web arayüzü
├── tests/              pytest, Postman ve Java testleri
└── rapor/              Makalenin LaTeX kaynağı ve PDF'i
```

---

## 📄 Proje Raporu
Projenin IEEE formatında hazırlanan makalesi: [Makaleyi okuyun (PDF)](rapor/makale.pdf)

---

## 📐 Proje Diyagramları ve Uygulama İşleyişi
[📄 Proje Use Case Diyagramı (PDF)](ProjeUseCaseDiyagrami.pdf)

* Bu diyagram, sistemin üç aktörünü ve kullanım senaryolarını göstermektedir. Kullanıcı işlem bilgilerini girerek dolandırıcılık tahmini alır, karar eşiğini değiştirerek etkisini inceler ve model metriklerini görüntüler; API istemcisi aynı tahmin hizmetine JSON ile erişir ve servis durumunu sorgular; geliştirici ise modelleri eğitir, karşılaştırır ve sonuçları kaydeder.

[📄 Proje Class Diyagramı (PDF)](ProjeClassDiyagrami.pdf)

* Sınıf diyagramı, uygulamanın güncel kod yapısını göstermektedir. Merkezdeki FraudModel sınıfı modelin yüklenmesi, eğitilmesi, ölçülmesi ve tahmin üretmesinden sorumludur. Flask tabanlı app modülü HTTP isteklerini karşılayıp işi bu sınıfa devreder. Logistic Regression, Decision Tree ve Random Forest modellerinin her biri, ön işleme ve SMOTE adımlarını da içeren ayrı bir Pipeline içinde saklanır.

[📄 Proje Activity Diyagramı (PDF)](ProjeActivityDiyagrami.pdf)

* Aktivite diyagramı, bir işlemin değerlendirilme sürecini adım adım göstermektedir. Modelin hazır olup olmadığı ve girdinin geçerliliği kontrol edildikten sonra ön işleme uygulanır, dolandırıcılık olasılığı üç modelle hesaplanır ve karar veren model olan Random Forest'ın olasılığı 0,5 veya üzerindeyse işlem şüpheli olarak etiketlenir.

[📄 Uygulama İşleyişi (PDF)](Uygulamaİsleyisi.pdf)

* Bu akış şeması, sistemin çalışma anındaki anlık karar mekanizmasını özetlemektedir. Kullanıcıdan alınan işlem bilgileri analiz edilerek dolandırıcılık olasılığı hesaplanmaktadır. Olasılık %50 veya üzerindeyse işlem şüpheli, altındaysa normal olarak etiketlenmekte; sonuç ve hesaplanan olasılık kullanıcıya ekranda gösterilmektedir.

---

## 📚 Literatür

🔗 **Makale Bağlantısı:** [Denetimli Makine Öğrenmesi Yöntemleri ile Kredi Kartı Sahteciliğini Tahmin Etme: Karşılaştırmalı Analiz (PDF)](https://dergipark.org.tr/tr/pub/iuipad/article/1433315)

* 📝 **Kısa Özet:** Bu çalışmada, bir kamu bankasına ait 13.050 gerçek kredi kartı işlemi incelenmiş; Python kullanılarak Lojistik Regresyon, Karar Ağaçları, Rassal Orman ve Gradyan Güçlendirme algoritmaları test edilmiştir. Çalışma sonucunda Karar Ağacı algoritmasının %93.1 doğruluk oranıyla en az hatalı tahmini yapan model olduğu kanıtlanmıştır.

* 💡 **Projeye Gerekçesi:** Literatürdeki bu sonuç doğrultusunda, projemizde gerçek veri setleri üzerinde yüksek başarı gösteren ağaç tabanlı sınıflandırma algoritmalarını (Karar Ağacı ve Rassal Orman) benimseme kararımız akademik olarak gerekçelendirilmiştir.

🔗 **Makale Bağlantısı:** [Kredi Kartı Dolandırıcılık Tespitinde Makine Öğrenme Algoritmalarının Karşılaştırmalı Analizi (PDF)](https://openaccess.gedik.edu.tr/items/b90021f9-cb21-411f-91d0-271816887789)

* 📝 **Kısa Özet:** Bu çalışmada, 284.807 işlem içeren kredi kartı veri kümesindeki sınıf dengesizliği SMOTE yöntemi ile giderilmiş; Lojistik Regresyon, Destek Vektör Makineleri, Karar Ağaçları, Rastgele Orman ve Yapay Sinir Ağları (ANN) test edilmiştir. Çalışma sonucunda Yapay Sinir Ağları %99.94 doğruluk oranıyla en yüksek başarıyı sağlarken, Karar Ağaçları ve Rastgele Orman modellerinin de yüksek doğruluk, dengeli sonuçlar ve açıklanabilirlik sunduğu kanıtlanmıştır.

* 💡 **Projeye Gerekçesi:** Literatürdeki bu sonuç doğrultusunda, projemizde veri dengesizliğini gidermek için SMOTE yöntemini benimseme ve yüksek başarı gösteren ağaç tabanlı makine öğrenme modellerini kullanma kararımız akademik olarak gerekçelendirilmiştir.

🔗 **Makale Bağlantısı:** [Kartlı Ödeme Sistemlerinde Dolandırıcılık: Türler, Tehdit Analizi ve Önleme Stratejileri (PDF)](https://dergipark.org.tr/tr/pub/pabd/article/1973689)

* 📝 **Kısa Özet:** Bu çalışmada, kartlı ödeme sistemlerindeki dolandırıcılıklar ATM, kart, üye işyeri ve dijital/uzaktan kanallar (CNP, SIM swap, dijital cüzdan) olmak üzere sistematik bir taksonomiyle sınıflandırılmış; risk matrisi ve PCI-DSS/EMV standartlarını içeren çok katmanlı koruma çerçevesi sunulmuştur.

* 💡 **Projeye Gerekçesi:** Literatürdeki bu kapsamlı sektörel tehdit analizi, projemizin iş gereksinimleri, risk yönetimi ve sistem güvenlik standartlarının gerçek dünya regülasyonlarına uyumlu şekilde modellenmesini sağlamıştır.

---

## 🤝 Ekip ve Roller

Çevik proje geliştirme yönteminin prensiplerine uygun olacak şekilde her ekip üyesi projenin her aşamasında aktif rol oynamaktadır. Projedeki temel sorumluluk alanları ise aşağıda açıklandığı şekilde dağıtılmıştır.

* **Naz   [[@Th3BourbonKid]](https://github.com/Th3BourbonKid) - Dokümantasyon Sorumlusu & İş Analisti:**
Literatür taramasının yönetilmesi, proje dokümantasyonunun oluşturulması, proje gereksinimlerinin belirlenmesi, proje ara raporlarının ve final raporunun hazırlanması, diyagramların oluşturulması.

* **Kerem   [[@kerem-vi]](https://github.com/kerem-vi) - Yazılımcı & Test Uzmanı:**
Logistic Regression, Decision Tree ve Random Forest modellerinin kodlanması, model eğitimlerinin yapılması ve parametrelerinin belirlenmesi.
Model başarı metriklerinin ölçülmesi, modeller arası karşılaştırmalar yapılıp belgelenmesi, hata analizleri.

* **Kaan   [[@kaanardakaba]](https://github.com/kaanardakaba) - Süreç Yöneticisi & Veri Analisti:**
Proje Kanban panosunun ve iş akışının yönetilmesi, README dosyasının güncel tutulması, repo düzeni, veri setinin incelenmesi ve keşifsel veri analizi, gerekli ön işleme adımlarının uygulanması.
