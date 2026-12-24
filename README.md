# 🛡️ Online Payments Fraud Detection — Classification Project

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://anil-online-payments-fraud-detection.streamlit.app/)
[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-yellow)](https://huggingface.co/Anl08By/Online_Payments_Fraud_Detection_Classification_Project)
[![Python](https://img.shields.io/badge/Python-3.11%2B-blue)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange)](https://www.tensorflow.org/)

**PaySim** mobil para simülasyonu loglarına dayanan **6.36 milyon** finansal işlem verisi üzerinde aşırı sınıf dengesizliğini yöneterek ve muhasebe bakiye tutarsızlıklarını yakalayan özellikler türeterek sahte işlemleri (**Online Payment Fraud**) tespit eden Makine Öğrenmesi ve Derin Öğrenme (ANN) projesi.

🔗 **Canlı Uygulama (Streamlit):** [https://anil-online-payments-fraud-detection.streamlit.app/](https://anil-online-payments-fraud-detection.streamlit.app/)  
📦 **Model Ağırlıkları (Hugging Face Hub):** [Anl08By/Online_Payments_Fraud_Detection_Classification_Project](https://huggingface.co/Anl08By/Online_Payments_Fraud_Detection_Classification_Project)

---

## 📌 Proje Özeti ve İş Akışı

1. **Büyük Veri Analizi ve Sınıf Dengeleme (`Random Under-Sampling`):** Kaggle (`kagglehub`) üzerinden indirilen **6.362.620** satırlık ham veri setinde `6.354.407` normal işleme karşılık yalnızca **`8.213` (`%0.129`)** dolandırıcılık işlemi bulunduğu saptanmıştır. Çoğunluk sınıfı yanlılığını ve bellek darboğazını önlemek amacıyla tüm gerçek dolandırıcılık vakaları korunup eşit sayıda normal işlem örneklenerek **`16.426`** satırlık (`%50 - %50`) dengeli veri seti oluşturulmuş ve `stratify=y` ile test setinde (`1.643 / 1.643`) bu oran korunmuştur.
2. **Alan Bilgisi Odaklı Özellik Mühendisliği (Feature Engineering):**
   - **`hour`:** İşlemin günün hangi saat diliminde gerçekleştiğini yakalayan zaman özelliği (`step % 24`).
   - **`errorBalanceOrig`:** Gönderici hesabın işlem sonrası bakiyesi ile tutar toplamının başlangıç bakiyesinden sapması (`newbalanceOrig + amount - oldbalanceOrg`).
   - **`errorBalanceDest`:** Alıcı hesabın başlangıç bakiyesi ile tutar toplamının yeni bakiyeden sapması (`oldbalanceDest + amount - newbalanceDest`).
   - **`isMerchantDest`:** Dolandırıcılık vakalarının yalnızca `TRANSFER` ve `CASH_OUT` tiplerinde gerçekleşmesi ve ticari üye işyerlerinde (`M...`) görülmemesi kuralını kodlayan ikili bayrak değişkeni.
3. **Aykırı Değer Koruması:** Yüksek tutarlı işlemler veri hatası değil doğrudan hesap boşaltma (`Fraud`) sinyali olduğu için `IQR` baskılaması yapılmadan korunmuştur.
4. **Modelleme ve Canlı Dağıtım:** 10 geleneksel ML modeli ve `32-16-8` mimarili `Sigmoid` çıkışlı ANN modeli eğitilerek Hugging Face Hub ve Streamlit Cloud üzerinde canlıya alınmıştır.

---

## 📊 Model Performans Karşılaştırması (Test Seti: 3.286 İşlem)

| Model                           |  Accuracy  |  Precision  |   Recall    |  F1-Score  |
| :------------------------------ | :--------: | :---------: | :---------: | :--------: |
| **CatBoostClassifier**          | **%99.94** |   %99.94    |   %99.94    | **%99.94** |
| **XGBClassifier**               | **%99.94** |   %99.94    |   %99.94    | **%99.94** |
| **RandomForestClassifier**      | **%99.94** | **%100.00** |   %99.88    | **%99.94** |
| **GradientBoostingClassifier**  |   %99.85   |   %99.82    |   %99.88    |   %99.85   |
| **DecisionTreeClassifier**      |   %99.79   |   %99.58    | **%100.00** |   %99.79   |
| **AdaBoostClassifier**          |   %99.73   |   %99.76    |   %99.70    |   %99.73   |
| **LogisticRegression**          |   %95.95   |   %96.09    |   %95.80    |   %95.95   |
| **KNeighborsClassifier**        |   %95.50   |   %95.50    |   %95.50    |   %95.50   |
| **BernoulliNB**                 |   %91.02   |   %91.10    |   %90.93    |   %91.01   |
| **GaussianNB**                  |   %67.50   |   %60.60    | **%100.00** |   %75.47   |
| **ANN (Deep Learning - Keras)** |   %97.50   |   %99.56    |   %95.44    |   %97.45   |

---

## 📂 Proje Dizin Yapısı

```text
├── Online_Payments_Fraud_Detection_Classification_Project_Solution.ipynb  # EDA, Under-Sampling, ML & ANN Eğitimi
├── app.py                                                                 # Streamlit Web Uygulaması (HF Hub Entegreli)
├── requirements.txt                                                       # Gerekli Python Kütüphaneleri
├── .gitignore                                                             # Git Hariç Tutma Kuralları
└── README.md                                                              # Proje Dokümantasyonu
```

---

## 🚀 Yerel Kurulum ve Çalıştırma

```bash
# Depoyu klonlayın
git clone [https://github.com/ANIL08BY/Online_Payments_Fraud_Detection_Classification_Project.git](https://github.com/ANIL08BY/Online_Payments_Fraud_Detection_Classification_Project.git)
cd Online_Payments_Fraud_Detection_Classification_Project

# Bağımlılıkları yükleyin
pip install -r requirements.txt

# Streamlit uygulamasını başlatın (Modeller Hugging Face Hub'dan otomatik indirilir)
streamlit run app.py
```

---

## 👤 Geliştirici

**Anıl Bilgehan Yüzgeç**

- GitHub: [@ANIL08BY](https://github.com/ANIL08BY)
- Hugging Face: [@Anl08By](https://huggingface.co/Anl08By)
