import streamlit as st
import joblib
import re
import pandas as pd
import numpy as np
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from nltk.corpus import stopwords
import nltk
import matplotlib.pyplot as plt

# ==========================================
# 1. CLASS NATIVE (WAJIB ADA)
# ==========================================
class NativeTFIDF:
    def __init__(self, max_features=1000):
        self.vocab = []
        self.idf = {}
        self.max_features = max_features
    def fit_transform(self, documents): pass 
    def transform(self, documents):
        matrix = []
        doc_words = [doc.split() for doc in documents]
        for doc in doc_words:
            vector = []
            doc_len = len(doc)
            doc_counter = {w: doc.count(w) for w in doc}
            for word in self.vocab:
                tf = doc_counter.get(word, 0) / doc_len if doc_len > 0 else 0
                tfidf = tf * self.idf.get(word, 0)
                vector.append(tfidf)
            matrix.append(vector)
        return np.array(matrix)

class NativeKMeans:
    def __init__(self, n_clusters=3, max_iter=100, tol=1e-4):
        self.k = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.centroids = None
        self.labels = None
    def hitung_jarak(self, point, centers):
        return np.sqrt(np.sum((centers - point) ** 2, axis=1))
    def predict(self, X_new):
        return np.array([np.argmin(self.hitung_jarak(x, self.centroids)) for x in X_new])

# ==========================================
# 2. CONFIG & RESOURCES
# ==========================================
st.set_page_config(page_title="SPK Shopee Dashboard", page_icon="📊", layout="wide")

@st.cache_resource
def load_resources():
    try: nltk.data.find('corpora/stopwords')
    except LookupError: nltk.download('stopwords')
    stop_words = set(stopwords.words('indonesian'))
    stop_words.update({'nya', 'yg', 'ga', 'gak', 'shopee', 'aplikasi', 'min', 'kak'})
    factory = StemmerFactory()
    stemmer = factory.create_stemmer()
    return stop_words, stemmer

stop_words, stemmer = load_resources()

def bersihkan_teks(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    words = text.split()
    clean = [stemmer.stem(w) for w in words if w not in stop_words and len(w) > 2]
    return " ".join(clean)

@st.cache_resource
def load_model():
    try:
        model = joblib.load('model_native_shopee.pkl')
        vectorizer = joblib.load('vectorizer_native.pkl')
        return model, vectorizer
    except:
        return None, None

model, vectorizer = load_model()

# --- FUNGSI HYBRID BATCH (VERSI CEPAT UNTUK DASHBOARD) ---
def hybrid_predict_simple(text):
    text_lower = str(text).lower()
    kw_biaya = ['mahal', 'murah', 'ongkir', 'biaya', 'harga', 'saldo', 'voucher', 'koin', 'cod', 'bayar']
    kw_logistik = ['kirim', 'kurir', 'paket', 'lambat', 'lama', 'sampai', 'status', 'gerak', 'spx', 'jnt', 'ekspedisi']
    kw_teknis = ['error', 'bug', 'lemot', 'lelet', 'berat', 'force', 'close', 'buka', 'login', 'update', 'down', 'keluar', 'susah']

    if any(w in text_lower for w in kw_teknis): return "TEKNIS"
    if any(w in text_lower for w in kw_biaya): return "BIAYA"
    if any(w in text_lower for w in kw_logistik): return "LOGISTIK"
    return "TEKNIS" # Default aman

# --- FUNGSI HYBRID DETAIL (UNTUK CEK SATUAN) ---
def hybrid_predict_detail(text, model, vectorizer):
    text_lower = text.lower()
    kw_biaya = ['mahal', 'murah', 'ongkir', 'biaya', 'harga', 'saldo', 'voucher', 'cod']
    kw_logistik = ['kirim', 'kurir', 'paket', 'lambat', 'lama', 'sampai', 'status', 'spx']
    kw_teknis = ['error', 'bug', 'lemot', 'lelet', 'berat', 'force', 'close', 'buka']

    kategori = "TEKNIS"; cid = 2
    if any(w in text_lower for w in kw_teknis): kategori, cid = "TEKNIS", 2
    elif any(w in text_lower for w in kw_biaya): kategori, cid = "BIAYA", 1
    elif any(w in text_lower for w in kw_logistik): kategori, cid = "LOGISTIK", 0
    else:
        # Fallback Model
        if model and vectorizer:
            clean = bersihkan_teks(text)
            vec = vectorizer.transform([clean])
            cid = model.predict(vec)[0]
            if cid == 1: kategori = "BIAYA"
            elif cid == 0: kategori = "LOGISTIK"
            else: kategori = "TEKNIS"
            
    return kategori, cid

# ==========================================
# 3. UI DASHBOARD
# ==========================================
st.title("📊 SPK Analisis Shopee (Native K-Means)")
st.divider()

if model is None:
    st.error("❌ File PKL Tidak Ditemukan!")
    st.stop()

# --- PILIHAN MENU ---
tab1, tab2 = st.tabs(["🔍 Cek Satu Per Satu", "📈 Dashboard SPK (Analisis File)"])

# === TAB 1: CEK MANUAL ===
with tab1:
    col1, col2 = st.columns([2, 1])
    with col2:
        st.subheader("💡 Contoh")
        if "txt" not in st.session_state: st.session_state.txt = ""
        if st.button("📱 Aplikasi Berat", use_container_width=True): st.session_state.txt = "Aplikasi berat banget sering force close padahal sinyal bagus"
        if st.button("💸 Ongkir Mahal", use_container_width=True): st.session_state.txt = "Ongkirnya mahal sekali padahal jarak dekat"
        if st.button("📦 Paket Lambat", use_container_width=True): st.session_state.txt = "Kurir lama banget kirim paketnya gak nyampe-nyampe"
    
    with col1:
        st.subheader("📝 Input Keluhan")
        txt = st.text_area("Masukkan ulasan:", value=st.session_state.txt, height=150)
        tombol = st.button("🔍 ANALISIS SEKARANG", type="primary")

    if tombol and txt:
        kategori, cid = hybrid_predict_detail(txt, model, vectorizer)
        
        # --- PERBAIKAN LOGIKA PRIORITAS DI SINI ---
        if kategori == "BIAYA":
            label = "Masalah BIAYA / SALDO"
            icon = "💸"
            color = "blue"         # Tetap Biru
            prio = "Menengah"      # Diganti ke MENENGAH sesuai request
            rek = "Cek riwayat transaksi / Voucher."
            
        elif kategori == "LOGISTIK":
            label = "Masalah LOGISTIK"
            icon = "📦"
            color = "orange"       # Tetap Orange
            prio = "Normal"        # Diganti ke NORMAL sesuai request
            rek = "Evaluasi kurir."
            
        else:
            label = "Masalah TEKNIS / APLIKASI"
            icon = "📱"
            color = "red"
            prio = "TINGGI (URGENT)"
            rek = "Debug aplikasi."
        
        st.markdown(f"""
        <div style="padding: 20px; border-radius: 10px; border-left: 8px solid {color}; background: white; box-shadow: 0 2px 5px rgba(0,0,0,0.1);">
            <p style="color: grey; font-size: 14px; margin-bottom: 5px;">Terdeteksi Masuk: <b>Klaster {cid}</b></p>
            <h2 style="color: {color}; margin:0;">{icon} {label}</h2>
            <p style="font-size: 18px; margin-top: 10px;"><b>Prioritas:</b> {prio}</p>
            <p><b>Rekomendasi:</b> {rek}</p>
        </div>
        """, unsafe_allow_html=True)

# === TAB 2: DASHBOARD SPK ===
with tab2:
    st.markdown("### 📂 Analisis Prioritas Perbaikan")
    st.info("Fitur ini mengambil **1.000 sampel data** dari file yang diupload untuk menentukan prioritas perbaikan utama.")
    
    uploaded_file = st.file_uploader("Upload file data_shopy.csv / .xlsx", type=['csv', 'xlsx'])
    
    if uploaded_file:
        try:
            if uploaded_file.name.endswith('.csv'): df = pd.read_csv(uploaded_file)
            else: df = pd.read_excel(uploaded_file)
            
            if 'content' not in df.columns:
                st.error("❌ File harus punya kolom 'content'!")
            else:
                if len(df) > 1000:
                    df_process = df.sample(n=1000, random_state=42).reset_index(drop=True)
                else:
                    df_process = df.copy()
                
                st.success(f"✅ Berhasil mengambil sampel {len(df_process)} data untuk analisis.")
                
                if st.button("🚀 HITUNG PRIORITAS SPK"):
                    with st.spinner("⏳ Sedang menghitung..."):
                        # Prediksi
                        df_process['Kategori'] = df_process['content'].apply(hybrid_predict_simple)
                        counts = df_process['Kategori'].value_counts()
                        winner = counts.idxmax()
                        
                        # Logika Tampilan Dashboard
                        if winner == "TEKNIS":
                            pesan = "PERBAIKAN SISTEM APLIKASI (TEKNIS)"; saran = "Perbaiki Bug & Server."; warna = "red"
                        elif winner == "BIAYA":
                            pesan = "EVALUASI BIAYA & PROMO"; saran = "Revisi skema Ongkir."; warna = "blue"
                        else:
                            pesan = "PERBAIKAN PENGIRIMAN"; saran = "Tegur Mitra Logistik."; warna = "orange"
                        
                        st.divider()
                        st.markdown(f"""
                        <div style="padding: 30px; border: 4px solid {warna}; border-radius: 15px; background-color: #fdfdfd; text-align: center;">
                            <h3 style="color: grey;">MASALAH UTAMA (DARI 1000 SAMPEL):</h3>
                            <h1 style="color: {warna}; font-size: 40px; margin: 10px 0;">{winner}</h1>
                            <p style="font-size: 18px;"><b>Rekomendasi Utama:</b> {saran}</p>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        st.write("---")
                        c1, c2 = st.columns(2)
                        with c1: 
                            st.write("📊 **Grafik Distribusi Masalah**")
                            st.bar_chart(counts)
                        with c2:
                            st.write("📄 **Sampel Data Hasil Klasifikasi**")
                            st.dataframe(df_process[['content', 'Kategori']].head(50))
                            
        except Exception as e:
            st.error(f"Error: {e}")