import json
import os
import base64
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

# ====== KONFIGURASI (ubah sesuai kebutuhan) ======
APP_NAME = "CKDPredictor"
CREATOR = {
    "nama": "Fardhan Dwi Primantara",
    "npm": "202343500174",
    "kampus": "Universitas Indraprasta PGRI",
    "dosen": "Nurfidah Dwitiyanti, M.Si.",
    "github": "https://github.com/dwiprimantarafardhan-dot/praktikumMachineLearning",
}

st.set_page_config(page_title=f"{APP_NAME} - Prediksi Risiko Ginjal Kronis",
                   page_icon="🩺", layout="wide")

# ====== CSS ======
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background-color: #ffffff; color: #0f172a; }
#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; }
.block-container { max-width: 1100px; padding-top: 1rem; padding-bottom: 3rem; }

/* Warna teks label input form */
[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] label {
  color: #1e293b !important;
}

/* Warna ikon tanda tanya (?) tooltip */
[data-testid="stTooltipIcon"] svg {
  fill: #64748b !important;
  color: #64748b !important;
}

/* Warna teks caption */
[data-testid="stCaptionContainer"] p {
  color: #64748b !important;
}

/* Warna teks heading, paragraf, dan list pada latar putih */
[data-testid="stMarkdownContainer"] p:not(.hero p):not(.step p):not(.result p):not(button p),
[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] h2:not(.result h2),
[data-testid="stMarkdownContainer"] h3,
[data-testid="stMarkdownContainer"] h4:not(.step h4),
[data-testid="stMarkdownContainer"] h5 {
  color: #0f172a !important;
}

/* Warna teks metric */
[data-testid="stMetricLabel"] p {
  color: #475569 !important;
}
[data-testid="stMetricValue"] div {
  color: #0f766e !important;
}

.hero h1, .hero p, .hero .tag,
.step .n,
div[data-testid="stFormSubmitButton"] button,
div[data-testid="stFormSubmitButton"] button p {
  color: #ffffff !important;
}

.navbar { display:flex; justify-content:space-between; align-items:center;
  padding:.8rem 1.2rem; margin-bottom:1rem; background:#fff;
  border:1px solid #e2e8f0; border-radius:16px; }
.brand { font-weight:800; font-size:1.25rem; color:#0f766e; }
.badge { font-size:.8rem; font-weight:600; color:#0f766e; background:#ccfbf1;
  padding:.3rem .8rem; border-radius:999px; }

.hero { background:linear-gradient(135deg,#0f766e 0%,#0e7490 55%,#1d4ed8 100%);
  border-radius:24px; padding:3rem 2.5rem; color:#fff; margin-bottom:1.2rem; }
.hero .tag { display:inline-block; background:rgba(255,255,255,.18); padding:.3rem .9rem;
  border-radius:999px; font-size:.8rem; font-weight:600; margin-bottom:1rem; }
.hero h1 { font-size:2.5rem; font-weight:800; line-height:1.15; margin:0 0 .8rem 0; color:#fff; }
.hero p { font-size:1.05rem; opacity:.92; max-width:680px; margin:0; }

.stat { background:#fff; border:1px solid #e2e8f0; border-radius:16px;
  padding:1.1rem 1rem; text-align:center; }
.stat .v { font-size:1.8rem; font-weight:800; color:#0f766e; }
.stat .l { font-size:.8rem; color:#64748b; font-weight:500; }

.notice { background:#fffbeb; border:1px solid #fde68a; color:#92400e !important;
  border-radius:14px; padding:.9rem 1.1rem; margin:1rem 0; font-size:.92rem; }

.step { background:#fff; border:1px solid #e2e8f0; border-radius:16px; padding:1.2rem; height:100%; }
.step .n { width:36px; height:36px; border-radius:50%; background:#0f766e; color:#fff;
  display:flex; align-items:center; justify-content:center; font-weight:700; margin-bottom:.7rem; }
.step h4 { margin:0 0 .3rem 0; font-size:1rem; color:#0f172a; }
.step p { margin:0; font-size:.88rem; color:#64748b; }

.result { border-radius:20px; padding:1.8rem; margin-top:1rem; border:2px solid; }
.result h2 { margin:0 0 .3rem 0; font-size:1.6rem; font-weight:800; }
.bar { height:14px; background:#e2e8f0; border-radius:999px; overflow:hidden; margin:.8rem 0 .3rem 0; }
.bar > div { height:100%; border-radius:999px; }

/* ===== TAB: kotak berborder + garis hijau geser ===== */
div[data-baseweb="tab-list"] {
  gap: 10px !important;
  padding: 4px 2px 10px 2px !important;
  overflow: visible !important;
}
button[role="tab"], button[data-baseweb="tab"] {
  min-width: 150px !important;
  height: auto !important;
  padding: 10px 24px !important;
  background: #ffffff !important;
  border: 1.5px solid #cbd5e1 !important;
  box-shadow: inset 0 0 0 1.5px #cbd5e1 !important;
  border-radius: 10px !important;
  justify-content: center !important;
}
button[role="tab"] p, button[data-baseweb="tab"] p {
  font-weight: 600 !important;
  color: #475569 !important;
  margin: 0 !important;
  white-space: nowrap !important;
}
button[role="tab"]:hover, button[data-baseweb="tab"]:hover {
  border-color: #16a34a !important;
  box-shadow: inset 0 0 0 1.5px #16a34a !important;
}
button[role="tab"][aria-selected="true"], button[data-baseweb="tab"][aria-selected="true"] {
  background: #0f766e !important;
  border-color: #16a34a !important;
  box-shadow: inset 0 0 0 1.5px #16a34a !important;
}
button[role="tab"][aria-selected="true"] p, button[data-baseweb="tab"][aria-selected="true"] p {
  color: #ffffff !important;
}
div[data-baseweb="tab-highlight"] {
  display: block !important;
  background-color: #16a34a !important;
  height: 3px !important;
  border-radius: 999px !important;
  transition: all .3s ease !important;
}
div[data-baseweb="tab-border"] {
  background-color: transparent !important;
}

div[data-testid="stFormSubmitButton"] button {
  background:linear-gradient(135deg,#0f766e,#0e7490); color:#fff; border:none;
  border-radius:14px; padding:.75rem 1rem; font-weight:700; font-size:1.05rem; }
div[data-testid="stFormSubmitButton"] button:hover { filter:brightness(1.08); color:#fff; }
div[data-testid="stVerticalBlockBorderWrapper"] { border-radius:16px; }

/* ===== TAB TENTANG ===== */
.about-card { max-width:520px; margin:1rem auto; background:#fff; border:1px solid #e2e8f0;
  border-radius:24px; padding:2.2rem 1.5rem 2rem; text-align:center;
  box-shadow:0 10px 30px rgba(15,118,110,.10); }
.avatar { width:160px; height:160px; border-radius:50%; object-fit:cover; display:block;
  margin:0 auto 1.2rem auto; border:5px solid #fff;
  box-shadow:0 0 0 4px #0f766e, 0 10px 25px rgba(15,118,110,.25); }
.avatar-kosong { display:flex; align-items:center; justify-content:center;
  background:#ccfbf1; font-size:4rem; }
.about-nama { font-size:1.6rem; font-weight:800; color:#0f172a; margin-bottom:.5rem; }
.about-npm { display:inline-block; background:#ccfbf1; color:#0f766e; font-weight:700;
  font-size:.85rem; padding:.3rem .9rem; border-radius:999px; margin-bottom:.8rem; }
.about-kampus { color:#334155; font-weight:600; }
.about-dosen { color:#64748b; font-size:.92rem; margin:.3rem 0 1.3rem 0; }
.about-btn { display:inline-block; background:linear-gradient(135deg,#0f766e,#0e7490);
  color:#fff !important; text-decoration:none !important; font-weight:600;
  padding:.6rem 1.6rem; border-radius:12px; }

  .avatar { width:220px !important; height:220px !important; max-width:none !important;
  border-radius:50% !important; object-fit:cover !important;
  object-position:center 15% !important; display:block; margin:0 auto 1.2rem auto;
  border:5px solid #fff; box-shadow:0 0 0 4px #0f766e, 0 10px 25px rgba(15,118,110,.25); }
</style>
""", unsafe_allow_html=True)

FITUR_NUM = ["age", "bp", "sg", "al", "su", "bgr", "bu", "sc", "hemo"]
FITUR_KAT = ["htn", "dm"]
BASE = Path(__file__).parent
@st.cache_data
def muat_foto():
    for nama in ["foto.jpeg", "foto.jpg", "foto.png"]:
        p = BASE / nama
        if p.exists():
            mime = "image/png" if p.suffix == ".png" else "image/jpeg"
            return f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode()
    return None


# ====== MUAT MODEL & HITUNG METRIK ======
@st.cache_resource
def muat_model():
    return joblib.load(BASE / "model_ginjal.pkl")


@st.cache_data
def muat_data():
    df = pd.read_csv(BASE / "kidney_disease.csv")
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip().replace({"nan": np.nan, "?": np.nan})
    df = df[FITUR_NUM + FITUR_KAT + ["classification"]].copy()
    for col in FITUR_NUM:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["classification"] = df["classification"].map({"ckd": 1, "notckd": 0})
    return df.dropna(subset=["classification"])


@st.cache_data
def hitung_metrik():
    """Metrik pada data uji (split identik dengan train_ckd.py)."""
    df = muat_data()
    X = df.drop(columns=["classification"])
    X["BUN_Creatinine_Ratio"] = X["bu"] / (X["sc"] + 0.1)
    y = df["classification"].astype(int)
    _, X_te, _, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    m = muat_model()
    pred = m.predict(X_te)
    return {
        "Akurasi": accuracy_score(y_te, pred),
        "Presisi": precision_score(y_te, pred),
        "Recall": recall_score(y_te, pred),
        "F1": f1_score(y_te, pred),
        "ROC-AUC": roc_auc_score(y_te, m.predict_proba(X_te)[:, 1]),
    }


try:
    model = muat_model()
    data = muat_data()
    metrik = hitung_metrik()
    nama_model = type(model.steps[-1][1]).__name__
except Exception as e:
    st.error(f"Gagal memuat model/data: {e}. Pastikan model_ginjal.pkl dan kidney_disease.csv ada di folder ini.")
    st.stop()

# ====== NAVBAR & HERO ======
st.markdown(f"""
<div class="navbar"><span class="brand">🩺 {APP_NAME}</span>
<span class="badge">Proyek Machine Learning · CRISP-DM</span></div>
<div class="hero">
  <span class="tag">Skrining Dini · Berbasis AI</span>
  <h1>Prediksi Risiko Penyakit Ginjal Kronis Sejak Dini</h1>
  <p>Aplikasi web berbasis machine learning yang memperkirakan risiko penyakit ginjal kronis
  (CKD) dari 11 indikator klinis hasil laboratorium dan riwayat medis.</p>
</div>
""", unsafe_allow_html=True)

s1, s2, s3, s4 = st.columns(4)
for col, (nilai, label) in zip(
    [s1, s2, s3, s4],
    [(f"{metrik['Akurasi']:.1%}", "Akurasi model"),
     (f"{metrik['ROC-AUC']:.1%}", "Skor ROC-AUC"),
     (f"{len(data)}", "Data pasien"),
     ("11", "Indikator klinis")]):
    col.markdown(f'<div class="stat"><div class="v">{nilai}</div><div class="l">{label}</div></div>',
                 unsafe_allow_html=True)

st.markdown("""<div class="notice"><b>Penting untuk dipahami.</b> Hasil prediksi hanya bersifat
edukasi dan bukan diagnosis medis. Untuk kepastian kondisi kesehatan, konsultasikan dengan dokter
atau tenaga medis profesional.</div>""", unsafe_allow_html=True)

tab_pred, tab_cara, tab_data, tab_model, tab_tentang = st.tabs(
    ["🔍 Prediksi", "📖 Cara Pakai", "📊 Data", "🧠 Model", "👤 Tentang"])

# ====== TAB PREDIKSI ======
with tab_pred:
    st.subheader("Cek Risiko Ginjal")
    st.caption("Isi data klinis yang sebenarnya agar hasil estimasi akurat. Arahkan kursor ke ikon (?) untuk penjelasan.")

    with st.form("form_prediksi"):
        c1, c2, c3 = st.columns(3)
        with c1:
            with st.container(border=True):
                st.markdown("##### 🧑 Data Diri & Riwayat")
                age = st.number_input("Usia (tahun)", 1, 100, 45)
                bp = st.number_input("Tekanan darah diastolik (mm/Hg)", 40, 180, 80)
                htn = st.selectbox("Riwayat hipertensi", ["no", "yes"],
                                   format_func=lambda x: "Ya" if x == "yes" else "Tidak")
                dm = st.selectbox("Riwayat diabetes melitus", ["no", "yes"],
                                  format_func=lambda x: "Ya" if x == "yes" else "Tidak")
        with c2:
            with st.container(border=True):
                st.markdown("##### 🧪 Pemeriksaan Urin")
                sg = st.selectbox("Berat jenis urin (specific gravity)",
                                  [1.005, 1.010, 1.015, 1.020, 1.025], index=3,
                                  help="Mengukur kepekatan urin. Nilai rendah dapat menandakan ginjal kurang mampu memekatkan urin.")
                al = st.selectbox("Albumin urin (0-5)", [0, 1, 2, 3, 4, 5],
                                  help="Protein dalam urin. Nilai tinggi adalah salah satu tanda kerusakan ginjal.")
                su = st.selectbox("Gula urin (0-5)", [0, 1, 2, 3, 4, 5])
        with c3:
            with st.container(border=True):
                st.markdown("##### 🩸 Laboratorium Darah")
                bgr = st.number_input("Gula darah acak (mg/dl)", 50, 500, 110)
                bu = st.number_input("Blood urea (mg/dl)", 5.0, 400.0, 30.0, step=1.0)
                sc = st.number_input("Serum creatinine (mg/dl)", 0.2, 30.0, 1.0, step=0.1,
                                     help="Indikator utama fungsi ginjal; nilai naik saat fungsi ginjal menurun.")
                hemo = st.number_input("Hemoglobin (gms)", 3.0, 20.0, 14.5, step=0.1)

        kirim = st.form_submit_button("Prediksi Sekarang", use_container_width=True)

    if kirim:
        rasio = bu / (sc + 0.1)  # feature engineering identik dengan training
        pasien = pd.DataFrame(
            [[age, bp, sg, al, su, bgr, bu, sc, hemo, htn, dm, rasio]],
            columns=FITUR_NUM + FITUR_KAT + ["BUN_Creatinine_Ratio"])
        pred = int(model.predict(pasien)[0])
        prob = float(model.predict_proba(pasien)[0][1])

        if pred == 1:
            warna, bg, judul = "#dc2626", "#fef2f2", "Risiko TINGGI Penyakit Ginjal Kronis"
            saran = ["Segera konsultasikan hasil ini dengan dokter atau dokter spesialis ginjal (nefrologi).",
                     "Lakukan pemeriksaan lanjutan (misalnya eGFR dan urinalisis lengkap).",
                     "Kendalikan tekanan darah dan gula darah sesuai arahan dokter."]
        else:
            warna, bg, judul = "#16a34a", "#f0fdf4", "Risiko RENDAH / Normal"
            saran = ["Parameter klinis berada dalam pola yang tidak mengarah ke CKD.",
                     "Jaga hidrasi, pola makan seimbang, dan aktivitas fisik rutin.",
                     "Lakukan pemeriksaan kesehatan berkala, terutama bila ada hipertensi atau diabetes."]

        st.markdown(f"""
        <div class="result" style="background:{bg}; border-color:{warna};">
          <h2 style="color:{warna};">{judul}</h2>
          <div style="color:#475569;">Probabilitas CKD menurut model</div>
          <div class="bar"><div style="width:{prob*100:.1f}%; background:{warna};"></div></div>
          <b style="color:{warna}; font-size:1.3rem;">{prob:.1%}</b>
        </div>""", unsafe_allow_html=True)

        r1, r2 = st.columns([3, 2])
        with r1:
            st.markdown("**Saran tindak lanjut**")
            for s in saran:
                st.markdown(f"- {s}")
        with r2:
            st.markdown("**Rasio BUN/Kreatinin**")
            st.metric("BUN_Creatinine_Ratio", f"{rasio:.1f}")
        st.caption("Hasil ini estimasi statistik dari model, bukan pengganti diagnosis dokter.")

# ====== TAB CARA PAKAI ======
with tab_cara:
    st.subheader("Cara Menggunakan Aplikasi")
    langkah = [("Siapkan data klinis", "Siapkan hasil lab dasar: kreatinin, ureum, hemoglobin, gula darah, dan hasil urinalisis."),
               ("Isi formulir", "Lengkapi 11 indikator pada tab Prediksi. Beberapa kolom punya penjelasan singkat."),
               ("Klik prediksi", "Tekan tombol \"Prediksi Sekarang\". Model menghitung estimasi dalam hitungan detik."),
               ("Baca hasil", "Anda menerima klasifikasi risiko, persentase probabilitas, dan saran tindak lanjut.")]
    cols = st.columns(4)
    for i, (col, (jd, ds)) in enumerate(zip(cols, langkah), 1):
        col.markdown(f'<div class="step"><div class="n">{i}</div><h4>{jd}</h4><p>{ds}</p></div>',
                     unsafe_allow_html=True)

# ====== TAB DATA ======
with tab_data:
    st.subheader("Data yang Digunakan")
    n_ckd = int(data["classification"].sum())
    st.write(f"Model dilatih dengan **Chronic Kidney Disease Dataset** (Kaggle). Setelah pembersihan terdapat "
             f"**{len(data)} baris**: {n_ckd} pasien CKD dan {len(data) - n_ckd} pasien non-CKD.")
    ket = pd.DataFrame([
        ("age", "Usia pasien (tahun)"), ("bp", "Tekanan darah diastolik (mm/Hg)"),
        ("sg", "Berat jenis urin"), ("al", "Albumin urin (0-5)"), ("su", "Gula urin (0-5)"),
        ("bgr", "Gula darah acak (mg/dl)"), ("bu", "Blood urea (mg/dl)"),
        ("sc", "Serum creatinine (mg/dl)"), ("hemo", "Hemoglobin (gms)"),
        ("htn", "Riwayat hipertensi (yes/no)"), ("dm", "Riwayat diabetes melitus (yes/no)"),
        ("BUN_Creatinine_Ratio", "Fitur rekayasa: bu / (sc + 0.1)")],
        columns=["Fitur", "Keterangan"])
    st.dataframe(ket, hide_index=True, use_container_width=True)
    dist = data["classification"].map({1: "CKD", 0: "Non-CKD"}).value_counts()
    st.bar_chart(dist)

# ====== TAB MODEL ======
with tab_model:
    st.subheader("Model Machine Learning")
    st.write(f"Model yang dipakai aplikasi ini: **{nama_model}**, dipilih dengan rumus "
             "`Skor Gabungan = 0.7 x F1 + 0.3 x (Interpretability / 5)`.")
    mc = st.columns(5)
    for col, (k, v) in zip(mc, metrik.items()):
        col.metric(k, f"{v:.1%}")
    st.caption("Metrik dihitung pada data uji (20%) dengan split identik saat training.")

    if (BASE / "hasil_model.json").exists():
        with open(BASE / "hasil_model.json", encoding="utf-8") as f:
            tabel = pd.DataFrame(json.load(f)).T
        tabel.index.name = "Model"
        st.markdown("**Perbandingan 3 algoritma**")
        st.dataframe(tabel, use_container_width=True)
    else:
        st.info("Tabel perbandingan 3 algoritma akan tampil di sini setelah `train_ckd.py` "
                "menyimpan `hasil_model.json`.")

# ====== TAB TENTANG ======
with tab_tentang:
    foto = muat_foto()
    if foto:
        avatar = f'<img class="avatar" src="{foto}" alt="Foto pembuat">'
    else:
        avatar = '<div class="avatar avatar-kosong">👤</div>'

    st.markdown(f"""
<div class="about-card">
{avatar}
<div class="about-nama">{CREATOR['nama']}</div>
<div class="about-npm">NPM {CREATOR['npm']}</div>
<div class="about-kampus">{CREATOR['kampus']}</div>
<div class="about-dosen">Dosen Pengampu: <b>{CREATOR['dosen']}</b></div>
<a class="about-btn" href="{CREATOR['github']}" target="_blank">Repository</a>
</div>
""", unsafe_allow_html=True)
    st.caption(f"© 2026 {APP_NAME}. Proyek tugas Machine Learning dengan metodologi CRISP-DM.")