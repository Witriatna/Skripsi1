import streamlit as st
import pandas as pd
import numpy as np
import cv2
from PIL import Image
import os
import hmac
import uuid
import joblib
from datetime import datetime
from xgboost import XGBRegressor

# ==========================================
# KONFIGURASI HALAMAN & FOLDER
# ==========================================
st.set_page_config(
    page_title="SkyAir - Prediksi Kualitas Udara",
    page_icon="🌤️",
    layout="wide"
)

DATA_DIR = "data"
IMG_DIR = os.path.join(DATA_DIR, "images")
MODEL_DIR = "models"
CSV_PATH = os.path.join(DATA_DIR, "dataset_fitur_aqi.csv")
PENDING_PATH = os.path.join(DATA_DIR, "dataset_baru.csv")

os.makedirs(IMG_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# Inisialisasi Session State untuk Login
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "username" not in st.session_state:
    st.session_state.username = ""

# ==========================================
# FUNGSI EKSTRAKSI FITUR & MACHINE LEARNING
# ==========================================
FEATURE_COLUMNS = [
    "R_mean", "R_std", "G_mean", "G_std", "B_mean", "B_std",
    "H_mean", "H_std", "S_mean", "S_std", "V_mean", "V_std",
    "brightness", "contrast", "contrast_brightness_ratio",
]


def decode_image(upload):
    """Gunakan decoder OpenCV yang sama dengan cv2.imread pada Colab."""
    raw = upload.getvalue()
    if not raw:
        raise ValueError("File gambar kosong.")
    # Pastikan format isi berkas sesuai dengan tipe yang diizinkan.
    from io import BytesIO
    with Image.open(BytesIO(raw)) as probe:
        if probe.format not in {"JPEG", "PNG"}:
            raise ValueError("Format gambar harus JPEG atau PNG.")
        if probe.width * probe.height > 25_000_000:
            raise ValueError("Resolusi gambar terlalu besar.")
        probe.verify()
    bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Gambar tidak dapat dibaca.")
    return bgr


def extract_image_features(bgr):
    """15 fitur, sama seperti fungsi ekstraksi Colab tanpa masking."""
    bgr = cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    features = {}
    for arr, names, divisors in [(rgb, "RGB", [255]*3), (hsv, "HSV", [179, 255, 255])]:
        for j, name in enumerate(names):
            values = arr[:, :, j].astype(np.float32) / divisors[j]
            features[name + "_mean"] = float(values.mean())
            features[name + "_std"] = float(values.std())
    values = gray.astype(np.float32) / 255.0
    features["brightness"] = float(values.mean())
    features["contrast"] = float(values.std())
    features["contrast_brightness_ratio"] = features["contrast"] / (features["brightness"] + 1e-8)
    if not np.isfinite(list(features.values())).all():
        raise ValueError("Fitur citra tidak valid.")
    return features


@st.cache_resource
def load_research_models():
    columns = list(joblib.load(os.path.join(MODEL_DIR, "feature_columns.joblib")))
    if columns != FEATURE_COLUMNS:
        raise ValueError("Urutan fitur model tidak sesuai dengan ekstraksi penelitian.")
    svr = joblib.load(os.path.join(MODEL_DIR, "model_svr_aqi.joblib"))
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler_xgboost_aqi.joblib"))
    xgb = XGBRegressor()
    xgb.load_model(os.path.join(MODEL_DIR, "model_xgboost_aqi.json"))
    for estimator in (svr, scaler, xgb):
        if estimator.n_features_in_ != len(columns):
            raise ValueError("Jumlah fitur model tidak sesuai.")
        names = getattr(estimator, "feature_names_in_", None)
        if names is not None and list(names) != columns:
            raise ValueError("Nama fitur model tidak sesuai.")
    return svr, xgb, scaler, columns


def predict_aqi(features):
    svr, xgb, scaler, columns = load_research_models()
    X = pd.DataFrame([features], columns=columns)
    # SVR sudah berisi MinMaxScaler dalam pipeline.
    pred_svr = float(svr.predict(X)[0])
    # XGBoost menerima hasil transformasi scaler yang disimpan dari Colab.
    pred_xgb = float(xgb.predict(scaler.transform(X))[0])
    if not np.isfinite([pred_svr, pred_xgb]).all():
        raise ValueError("Hasil prediksi tidak valid.")
    return pred_svr, pred_xgb, X


def read_dataset(path):
    if not os.path.exists(path):
        return pd.DataFrame(columns=["filename", "wilayah", "aqi", *FEATURE_COLUMNS])
    df = pd.read_csv(path)
    required = {"aqi", *FEATURE_COLUMNS}
    if not required.issubset(df.columns):
        raise ValueError("CSV tidak memiliki 15 fitur penelitian dan target AQI.")
    numeric = df[FEATURE_COLUMNS + ["aqi"]].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(numeric.to_numpy()).all() or not numeric["aqi"].between(0, 500).all():
        raise ValueError("CSV berisi fitur atau AQI yang tidak valid.")
    df[FEATURE_COLUMNS + ["aqi"]] = numeric
    return df


def get_aqi_category(aqi):
    """Mengembalikan kategori kualitas udara dan warna indikator"""
    if aqi <= 50:
        return "Baik (Good)", "🟢", "Udara bersih dan sehat untuk aktivitas luar ruangan."
    elif aqi <= 100:
        return "Sedang (Moderate)", "🟡", "Kualitas udara dapat diterima, namun sensitif bagi sebagian kecil orang."
    elif aqi <= 150:
        return "Tidak Sehat bagi Kelompok Sensitif", "🟠", "Penderita asma/gangguan pernapasan sebaiknya mengurangi aktivitas luar."
    elif aqi <= 200:
        return "Tidak Sehat (Unhealthy)", "🔴", "Setiap orang mulai dapat merasakan dampak kesehatan."
    elif aqi <= 300:
        return "Sangat Tidak Sehat", "🟣", "Kurangi aktivitas di luar ruangan."
    else:
        return "Berbahaya", "🟤", "Peringatan darurat kesehatan."


# ==========================================
# NAVIGASI SIDEBAR
# ==========================================
st.sidebar.title("🌤️ SkyAir Monitor")
st.sidebar.markdown("Prediksi Kualitas Udara Berbasis Citra Langit")

menu_options = ["Home", "Prediksi", "About"]
if st.session_state.logged_in:
    menu_options.append("Admin")
else:
    menu_options.append("Login")

choice = st.sidebar.radio("Navigasi Halaman", menu_options)

if st.session_state.logged_in:
    st.sidebar.success(f"Login sebagai: **{st.session_state.username}**")
    if st.sidebar.button("Logout"):
        st.session_state.logged_in = False
        st.session_state.username = ""
        st.rerun()

# ==========================================
# HALAMAN 1: HOME
# ==========================================
if choice == "Home":
    st.title("🌤️ Sistem Prediksi Kualitas Udara Berbasis Foto Langit")
    st.markdown("""
    Selamat datang di **SkyAir**, platform pemantauan dan prediksi indeks kualitas udara (*Air Quality Index* / AQI) 
    menggunakan teknologi **Computer Vision** dan **Machine Learning** (**SVR** & **XGBoost**).
    """)
    
    st.divider()
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.info("### 📸 1. Unggah Foto Langit\nAmbil foto langit terbuka menggunakan kamera ponsel atau unggah gambar yang sudah ada.")
    with col2:
        st.info("### ⚙️ 2. Ekstraksi Fitur Visual\nSistem menganalisis 15 fitur statistik RGB, HSV, kecerahan, kontras grayscale, dan rasio kontras terhadap kecerahan.")
    with col3:
        st.info("### 📊 3. Prediksi Ganda\nDapatkan estimasi nilai AQI secara instan dari perbandingan model **SVR** dan **XGBoost**.")

    st.divider()
    
    # Statistik Dataset Saat Ini
    st.subheader("📈 Ringkasan Dataset Sistem")
    m1, m2, m3 = st.columns(3)
    try:
        df_current = read_dataset(CSV_PATH)
        m1.metric("Data Penelitian Tersedia", len(df_current))
        m2.metric("Rata-rata AQI Dataset", f"{df_current['aqi'].mean():.1f}" if len(df_current) else "—")
        if df_current.empty:
            st.info("CSV fitur penelitian asli belum diimpor. Prediksi memakai model Colab yang tersimpan, bukan data dummy.")
    except Exception as exc:
        st.warning(f"Dataset penelitian belum dapat dibaca: {exc}")
    m3.metric("Algoritma", "SVR & XGBoost")

# ==========================================
# HALAMAN 2: PREDIKSI
# ==========================================
elif choice == "Prediksi":
    st.title("🔍 Prediksi Kualitas Udara dari Foto Langit")
    st.write("Unggah foto langit untuk memprediksi nilai AQI menggunakan model **SVR** dan **XGBoost**.")
    
    uploaded_file = st.file_uploader("Pilih gambar langit (JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        try:
            bgr = decode_image(uploaded_file)
        except (ValueError, OSError, cv2.error, Image.DecompressionBombError) as exc:
            st.error(f"Gambar tidak valid: {exc}")
            st.stop()
        image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        
        col_img, col_res = st.columns([1, 1.2])
        
        with col_img:
            st.image(image, caption="Foto Langit yang Diunggah", use_container_width=True)
            
        with col_res:
            if st.button("🚀 Analisis & Prediksi Sekarang", type="primary", use_container_width=True):
                with st.spinner("Mengekstrak fitur visual dan menjalankan model..."):
                    try:
                        features = extract_image_features(bgr)
                        pred_svr, pred_xgb, feature_df = predict_aqi(features)
                    except Exception as exc:
                        st.error(f"Prediksi gagal. Periksa file model dan versi dependensi: {exc}")
                        st.stop()

                    c1, c2 = st.columns(2)
                    for col, name, raw in [(c1, "SVR", pred_svr), (c2, "XGBoost", pred_xgb)]:
                        value = float(np.clip(raw, 0, 500))
                        kat, ikon, _ = get_aqi_category(value)
                        col.metric(f"Prediksi {name}", f"{value:.1f} AQI")
                        col.write(f"{ikon} {kat}")
                        if value != raw:
                            col.caption(f"Prediksi mentah: {raw:.1f}; tampilan dibatasi 0–500.")
                    st.caption("Estimasi model penelitian, bukan pengukuran langsung. Gunakan data pemantauan resmi untuk keputusan kesehatan.")

                    with st.expander("Lihat Detail Fitur Citra yang Diekstrak"):
                        st.dataframe(feature_df.style.format("{:.2f}"))

# ==========================================
# HALAMAN 3: ABOUT
# ==========================================
elif choice == "About":
    st.title("ℹ️ Tentang Aplikasi & Metodologi")
    
    st.markdown("""
    ### Bagaimana Foto Langit Bisa Memprediksi Kualitas Udara?
    Partikel polutan di atmosfer seperti **PM2.5** dan **PM10** menyebarkan cahaya matahari (hamburan *Mie* dan *Rayleigh*). 
    Semakin tinggi konsentrasi polutan di udara:
    - Warna langit bergeser dari **biru pekat** menjadi **putih keabu-abuan atau kecokelatan**.
    - Perubahan warna, saturasi, kecerahan dan kontras dapat menjadi indikator visual, tetapi juga dipengaruhi cuaca dan pencahayaan.
    - Sistem memakai mean dan standar deviasi RGB/HSV, brightness, contrast, dan rasio contrast/brightness (15 fitur).
    
    ### Algoritma yang Digunakan
    1. **Support Vector Regression (SVR):**
       Model regresi berbasis *Support Vector Machine* dengan kernel RBF (*Radial Basis Function*) yang efektif memetakan hubungan non-linear antara fitur warna citra dan nilai indeks kualitas udara pada dataset berukuran kecil hingga menengah.
    2. **Extreme Gradient Boosting (XGBoost):**
       Algoritma *ensemble learning* berbasis pohon keputusan (*decision tree*) yang menggabungkan banyak model lemah secara sekuensial untuk meminimalkan kesalahan prediksi (*residual error*) dengan akurasi tinggi.
    """)

# ==========================================
# HALAMAN 4: LOGIN
# ==========================================
elif choice == "Login":
    st.title("🔐 Login Administrator")
    st.write("Masuk untuk mengakses halaman pengumpulan dataset.")
    
    with st.form("login_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submit = st.form_submit_button("Masuk")
        
        if submit:
            try:
                admin = st.secrets["admin"]
                valid_user = hmac.compare_digest(username.encode(), str(admin["username"]).encode())
                valid_pass = hmac.compare_digest(password.encode(), str(admin["password"]).encode())
            except (KeyError, FileNotFoundError):
                st.error("Login belum dikonfigurasi. Hubungi administrator.")
                st.stop()
            if valid_user and valid_pass:
                st.session_state.logged_in = True
                st.session_state.username = username
                st.rerun()
            else:
                st.error("Username atau password salah.")

# ==========================================
# HALAMAN 5: ADMIN (TAMBAH DATASET & TRAIN)
# ==========================================
elif choice == "Admin":
    if not st.session_state.logged_in:
        st.warning("Anda harus login terlebih dahulu untuk mengakses halaman ini.")
    else:
        st.title("🛠️ Dashboard Admin - Manajemen Dataset")
        
        st.warning("Pelatihan ulang sementara dinonaktifkan hingga CSV penelitian asli dan skema evaluasi siap. Model penelitian tidak akan ditimpa.")
        st.caption("Data baru disimpan terpisah, belum menjadi data latih. Penyimpanan lokal dapat hilang saat redeployment; unduh CSV sebelum keluar.")
        tab1, tab2 = st.tabs(["➕ Tambah Dataset Baru", "📂 Kelola Dataset"])
        with tab1:
            with st.form("add_dataset_form", clear_on_submit=True):
                new_img = st.file_uploader("Upload Foto Langit", type=["jpg", "jpeg", "png"])
                wilayah = st.text_input("Wilayah pengambilan foto")
                actual_aqi = st.number_input("Nilai AQI aktual (referensi)", min_value=0.0, max_value=500.0, value=None, step=1.0)
                save_btn = st.form_submit_button("Simpan Data Baru")
            if save_btn:
                if new_img is None or not wilayah.strip() or actual_aqi is None:
                    st.error("Lengkapi foto, wilayah, dan nilai AQI aktual.")
                else:
                    try:
                        bgr = decode_image(new_img)
                        feats = extract_image_features(bgr)
                        filename = f"sky_{uuid.uuid4().hex}.png"
                        df = read_dataset(PENDING_PATH)
                        if not cv2.imwrite(os.path.join(IMG_DIR, filename), bgr):
                            raise OSError("Gagal menyimpan gambar.")
                        feats.update(filename=filename, wilayah=wilayah.strip(), aqi=actual_aqi,
                                     waktu_input=datetime.now().isoformat(timespec="seconds"))
                        df = pd.concat([df, pd.DataFrame([feats])], ignore_index=True)
                        df.to_csv(PENDING_PATH, index=False)
                        st.success(f"Data baru tersimpan. Total data baru: {len(df)}.")
                    except Exception as exc:
                        st.error(f"Gagal menyimpan data: {exc}")
        with tab2:
            try:
                pending = read_dataset(PENDING_PATH)
                st.subheader("Data Baru (Belum Dilatih)")
                st.dataframe(pending.tail(15), use_container_width=True)
                st.download_button("Unduh Data Baru (CSV)", pending.to_csv(index=False).encode("utf-8"),
                                   file_name="dataset_baru.csv", mime="text/csv", disabled=pending.empty)
            except Exception as exc:
                st.error(f"Gagal membaca dataset baru: {exc}")
            st.button("Latih Ulang Model (SVR & XGBoost)", disabled=True)
