import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from dotenv import load_dotenv
from huggingface_hub import hf_hub_download

load_dotenv()

# Sayfa yapılandırması
st.set_page_config(
    page_title="Online Payments Fraud Detection",
    page_icon="🛡️",
    layout="wide"
)

# Hugging Face Model Hub ve yerel klasör ayarları
HF_REPO_ID = os.getenv("HF_REPO_ID", "Anl08By/Online_Payments_Fraud_Detection_Classification_Project")
MODEL_DIR = "models_fraud"

MODEL_OPTIONS = {
    "CatBoost Classifier (Önerilen - En Yüksek F1 & Accuracy)": "CatBoostClassifier.pkl",
    "XGBoost Classifier": "XGBClassifier.pkl",
    "Random Forest Classifier": "RandomForestClassifier.pkl",
    "Gradient Boosting Classifier": "GradientBoostingClassifier.pkl",
    "Decision Tree Classifier": "DecisionTreeClassifier.pkl",
    "AdaBoost Classifier": "AdaBoostClassifier.pkl",
    "Logistic Regression": "LogisticRegression.pkl",
    "K-Nearest Neighbors (KNN)": "KNeighborsClassifier.pkl",
    "Bernoulli Naive Bayes": "BernoulliNB.pkl",
    "Gaussian Naive Bayes": "GaussianNB.pkl",
    "Yapay Sinir Ağı (ANN - Deep Learning)": "ann_model.keras",
}


def get_asset_path(filename: str) -> str:
    """Dosya yerelde varsa yerel yolu döner, yoksa Hugging Face Hub'dan indirir."""
    local_path = os.path.join(MODEL_DIR, filename)
    if os.path.exists(local_path):
        return local_path

    try:
        return hf_hub_download(repo_id=HF_REPO_ID, filename=filename)
    except Exception:
        return hf_hub_download(repo_id=HF_REPO_ID, filename=f"{MODEL_DIR}/{filename}")


@st.cache_resource
def load_preprocessors():
    """Ölçeklendirici ve eğitim özellik şemasını belleğe yükler."""
    scaler = joblib.load(get_asset_path("scaler.pkl"))
    feature_cols = joblib.load(get_asset_path("features.pkl"))
    return scaler, feature_cols


@st.cache_resource
def load_selected_model(model_filename: str):
    """Seçilen ML (.pkl) veya Derin Öğrenme (.keras) modelini yükler."""
    model_path = get_asset_path(model_filename)
    if model_filename.endswith(".keras"):
        return tf.keras.models.load_model(model_path)
    return joblib.load(model_path)


def prepare_input_features(raw_input: dict, feature_cols: list, scaler) -> np.ndarray:
    """Kullanıcı girdilerini eğitim şemasına (One-Hot + StandardScaler) dönüştürür."""
    input_df = pd.DataFrame([raw_input])
    input_encoded = pd.get_dummies(input_df)
    input_aligned = input_encoded.reindex(columns=feature_cols, fill_value=0)
    return scaler.transform(input_aligned)


# Başlık ve Açıklama
st.title("🛡️ Online Ödeme Dolandırıcılığı (Fraud) Tespit Sistemi")
st.markdown(
    "Finansal işlem türünü, zaman adımını ve gönderici/alıcı bakiye hareketlerini analiz ederek "
    "işlemin **Normal (`0`)** veya **Dolandırıcılık (`1`)** olma olasılığını tahmin eder."
)

# Yan Menü: Model Seçimi
st.sidebar.header("⚙️ Model Ayarları")
selected_model_label = st.sidebar.selectbox(
    "Tahmin Modelini Seçin",
    options=list(MODEL_OPTIONS.keys()),
    index=0
)
selected_model_file = MODEL_OPTIONS[selected_model_label]

st.sidebar.markdown("---")
st.sidebar.caption(f"📦 Hugging Face Repo: `{HF_REPO_ID}`")

# Ön işleme bileşenlerini yükle
try:
    scaler, feature_cols = load_preprocessors()
except Exception as err:
    st.error(
        f"Model ön işleme dosyaları yüklenemedi. Lütfen `{MODEL_DIR}/` klasörünün "
        f"veya `{HF_REPO_ID}` Hugging Face deposunun erişilebilir olduğundan emin olun.\n\n"
        f"Detay: {err}"
    )
    st.stop()

# Kullanıcı Girdi Formu
with st.form("fraud_detection_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("📋 İşlem ve Zaman Bilgileri")
        tx_type = st.selectbox(
            "İşlem Türü (Type)",
            options=["TRANSFER", "CASH_OUT", "PAYMENT", "CASH_IN", "DEBIT"]
        )
        step = st.number_input(
            "Zaman Adımı (Saat Adımı - Step, 1-744)",
            min_value=1, max_value=1000, value=24, step=1
        )
        dest_account_type = st.selectbox(
            "Alıcı Hesap Türü (Destination Account)",
            options=[
                "Müşteri Hesabı (C...)",
                "Ticari Üye İşyeri / Merchant (M...)"
            ]
        )

    with col2:
        st.subheader("💸 Gönderici Hesap ve Tutar")
        amount = st.number_input(
            "İşlem Tutarı ($ - Amount)",
            min_value=0.0, max_value=100000000.0, value=15000.0, step=100.0, format="%.2f"
        )
        oldbalance_org = st.number_input(
            "Gönderici İşlem Öncesi Bakiye ($ - oldbalanceOrg)",
            min_value=0.0, max_value=100000000.0, value=50000.0, step=100.0, format="%.2f"
        )
        newbalance_orig = st.number_input(
            "Gönderici İşlem Sonrası Bakiye ($ - newbalanceOrig)",
            min_value=0.0, max_value=100000000.0, value=35000.0, step=100.0, format="%.2f"
        )

    with col3:
        st.subheader("🏦 Alıcı Hesap Bakiyeleri")
        oldbalance_dest = st.number_input(
            "Alıcı İşlem Öncesi Bakiye ($ - oldbalanceDest)",
            min_value=0.0, max_value=400000000.0, value=10000.0, step=100.0, format="%.2f"
        )
        newbalance_dest = st.number_input(
            "Alıcı İşlem Sonrası Bakiye ($ - newbalanceDest)",
            min_value=0.0, max_value=400000000.0, value=25000.0, step=100.0, format="%.2f"
        )
        st.info(
            "💡 **Otomatik Türetilen Özellikler:** Günün saati (`hour`), gönderici/alıcı bakiye "
            "tutarsızlık farkları (`errorBalanceOrig`, `errorBalanceDest`) ve üye işyeri durumu "
            "(`isMerchantDest`) tahmin anında otomatik hesaplanır."
        )

    submitted = st.form_submit_button("🔍 İşlem Güvenliğini Analiz Et", use_container_width=True)

if submitted:
    # Türetilmiş özellikler (Notebook Feature Engineering ile birebir aynı formüller)
    hour = int(step) % 24
    error_balance_orig = float(newbalance_orig) + float(amount) - float(oldbalance_org)
    error_balance_dest = float(oldbalance_dest) + float(amount) - float(newbalance_dest)
    is_merchant_dest = 1 if "Merchant" in dest_account_type else 0

    raw_features = {
        "step": int(step),
        "type": tx_type,
        "amount": float(amount),
        "oldbalanceOrg": float(oldbalance_org),
        "newbalanceOrig": float(newbalance_orig),
        "oldbalanceDest": float(oldbalance_dest),
        "newbalanceDest": float(newbalance_dest),
        "hour": hour,
        "errorBalanceOrig": error_balance_orig,
        "errorBalanceDest": error_balance_dest,
        "isMerchantDest": is_merchant_dest,
    }

    try:
        scaled_input = prepare_input_features(raw_features, feature_cols, scaler)
        model = load_selected_model(selected_model_file)

        fraud_prob = None
        if selected_model_file.endswith(".keras"):
            prob_val = float(np.ravel(model.predict(scaled_input, verbose=0))[0])
            pred_label = 1 if prob_val > 0.5 else 0
            fraud_prob = prob_val
        else:
            pred_label = int(np.ravel(model.predict(scaled_input))[0])
            if hasattr(model, "predict_proba"):
                fraud_prob = float(model.predict_proba(scaled_input)[0][1])

        st.markdown("---")
        res_col1, res_col2 = st.columns([1, 1])

        with res_col1:
            st.subheader("📌 Analiz Sonucu")
            if pred_label == 1:
                st.error("### 🚨 Şüpheli İşlem / Dolandırıcılık Riski (isFraud: 1)")
                st.write(
                    "İşlem türü ve bakiye değişim örüntüsü yüksek dolandırıcılık (hesap boşaltma) "
                    "riski taşıyor. Ek kimlik doğrulaması veya geçici işlem blokesi önerilir."
                )
            else:
                st.success("### ✅ Güvenli / Normal İşlem (isFraud: 0)")
                st.write(
                    "İşlem parametreleri ve bakiye hareketleri olağan finansal akışla uyumlu görünüyor."
                )

            st.caption(
                f"**Model:** {selected_model_label} | "
                f"**Günün Saati (`hour`):** {hour:02d}:00 | "
                f"**Gönderici Bakiye Farkı:** ${error_balance_orig:,.2f} | "
                f"**Alıcı Bakiye Farkı:** ${error_balance_dest:,.2f}"
            )

        with res_col2:
            if fraud_prob is not None:
                normal_prob = 1.0 - fraud_prob
                st.subheader("📊 Sınıf Olasılık Dağılımı")
                st.progress(
                    min(max(normal_prob, 0.0), 1.0),
                    text=f"Normal İşlem (isFraud = 0): %{normal_prob * 100:.2f}"
                )
                st.progress(
                    min(max(fraud_prob, 0.0), 1.0),
                    text=f"Dolandırıcılık (isFraud = 1): %{fraud_prob * 100:.2f}"
                )

    except Exception as err:
        st.error(f"Tahmin sırasında bir hata oluştu: {err}")