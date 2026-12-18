"""
app.py - Aplikasi web Streamlit: Simulasi SIR dengan RK4 manual (TA-10)
Jalankan lokal : streamlit run app.py   -> http://localhost:8501
Deploy Railway : lihat Procfile / railway.json

Nama : Bayu Muhammad Ramadhan | NIM : 301240008 | Kelas : 5A
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from rk4 import (euler_solver, fit_curve_fit, grid_search, load_data,
                 model_eksponensial, model_sir, rk4_solver, rmse, simulasi_sir)

st.set_page_config(page_title="Simulasi SIR - RK4", page_icon="📈", layout="wide")
st.title("📈 Simulasi Sistem Dinamis Data-Driven dengan RK4")
st.caption("TA-10 Pemodelan dan Simulasi | Bayu Muhammad Ramadhan | 301240008 | 5A")

# ---------------- Sidebar: data ----------------
st.sidebar.header("1. Data")
up = st.sidebar.file_uploader("Unggah CSV (opsional)", type="csv")
sumber = up if up is not None else "data/covid_sample.csv"
raw = pd.read_csv(sumber)
st.sidebar.write("Kolom:", list(raw.columns))
kolI = st.sidebar.selectbox("Kolom Infected (aktif)", raw.columns,
                            index=list(raw.columns).index("infected") if "infected" in raw.columns else 0)
opsiR = ["(tidak ada)"] + list(raw.columns)
kolR = st.sidebar.selectbox("Kolom Recovered (kumulatif)", opsiR,
                            index=opsiR.index("recovered") if "recovered" in opsiR else 0)
if up is not None:
    up.seek(0)
df = load_data(sumber, col_I=kolI, col_R=kolR if kolR != "(tidak ada)" else "__none__")
N = st.sidebar.number_input("Total populasi N", 1000, 10**10, 1_000_000, step=10_000)
h = st.sidebar.select_slider("Step size h (hari)", [1.0, 0.5, 0.25, 0.1, 0.05], value=0.1)
I0 = float(df.I.iloc[0]); R0 = float(df.R.iloc[0]) if df.R.notna().all() else 0.0
pakai_R = bool(df.R.notna().all())

tab1, tab2, tab3, tab4 = st.tabs(["🎛️ Tuning Manual", "🤖 Tuning Otomatis",
                                   "⚖️ Euler vs RK4", "ℹ️ Tentang"])


def plot_overlay(Ysim, judul):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.hari, y=df.I, mode="markers", name="Data Infected",
                             marker=dict(color="crimson", size=6)))
    fig.add_trace(go.Scatter(x=df.hari, y=Ysim[:, 1], mode="lines", name="Simulasi RK4 (I)",
                             line=dict(color="royalblue", width=3)))
    if pakai_R:
        fig.add_trace(go.Scatter(x=df.hari, y=df.R, mode="markers", name="Data Recovered",
                                 marker=dict(color="seagreen", size=6)))
        fig.add_trace(go.Scatter(x=df.hari, y=Ysim[:, 2], mode="lines", name="Simulasi RK4 (R)",
                                 line=dict(color="navy", width=2, dash="dot")))
    fig.update_layout(title=judul, xaxis_title="Hari", yaxis_title="Jumlah orang",
                      height=450, legend=dict(orientation="h"))
    return fig


def tampil_hasil(beta, gamma):
    _, Y = simulasi_sir(beta, gamma, N, I0, R0, len(df), h)
    e_i = rmse(Y[:, 1], df.I)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("RMSE Infected", f"{e_i:,.0f}")
    c2.metric("R0 = β/γ", f"{beta / gamma:.2f}")
    c3.metric("Periode infeksi 1/γ", f"{1 / gamma:.1f} hari")
    c4.metric("Puncak (hari ke-)", f"{int(np.argmax(Y[:, 1]))}")
    st.plotly_chart(plot_overlay(Y, f"Data vs Simulasi (β={beta:.3f}, γ={gamma:.3f})"),
                    width="stretch")
    if pakai_R:
        st.write(f"RMSE Recovered: **{rmse(Y[:, 2], df.R):,.0f}**")


with tab1:
    st.subheader("Cara Manual: geser parameter, amati kurva")
    b = st.slider("β (laju penularan)", 0.05, 1.0, 0.30, 0.005)
    g = st.slider("γ (laju sembuh)", 0.02, 0.6, 0.10, 0.005)
    tampil_hasil(b, g)

with tab2:
    st.subheader("Cara Otomatis: Grid Search + Least Squares (scipy.optimize)")
    if st.button("Cari parameter terbaik"):
        with st.spinner("Mengoptimasi..."):
            gb, gg, _ = grid_search(df, N, n=15, h=0.5)
            b_opt, g_opt = fit_curve_fit(df, N, p0=(gb, gg), h=max(h, 0.1))
        st.success(f"Grid search awal: β={gb:.3f}, γ={gg:.3f}  →  "
                   f"Least squares: β={b_opt:.4f}, γ={g_opt:.4f}")
        tampil_hasil(b_opt, g_opt)
        st.info(f"Interpretasi: tiap orang terinfeksi menulari ±{b_opt:.2f} orang per hari, "
                f"dan sembuh rata-rata setelah ±{1 / g_opt:.1f} hari. "
                f"R0 = {b_opt / g_opt:.2f}.")

with tab3:
    st.subheader("Euler vs RK4 pada dy/dt = 0.5y, y(0)=2 (hand-trace modul)")
    hh = st.select_slider("Step size", [1.0, 0.5, 0.25, 0.1], value=1.0, key="h_eul")
    T = st.slider("Waktu akhir", 1, 10, 5)
    te, Ye = euler_solver(model_eksponensial, [2], 0, T, hh, args=(0.5,))
    tr, Yr = rk4_solver(model_eksponensial, [2], 0, T, hh, args=(0.5,))
    tt = np.linspace(0, T, 200)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=tt, y=2 * np.exp(0.5 * tt), name="Eksak", line=dict(color="black")))
    fig.add_trace(go.Scatter(x=te, y=Ye[:, 0], name="Euler", mode="lines+markers"))
    fig.add_trace(go.Scatter(x=tr, y=Yr[:, 0], name="RK4", mode="lines+markers"))
    st.plotly_chart(fig, width="stretch")
    ex = 2 * np.exp(0.5 * T)
    st.table(pd.DataFrame({"Metode": ["Euler", "RK4"],
                           "y(T)": [Ye[-1, 0], Yr[-1, 0]],
                           "Error absolut": [abs(Ye[-1, 0] - ex), abs(Yr[-1, 0] - ex)]}))
    st.caption(f"Nilai eksak y({T}) = {ex:.6f}. Satu langkah h=1: Euler 3.0, RK4 3.2969, eksak 3.2974.")

with tab4:
    st.markdown("""
**Model SIR**: dS/dt = −βSI/N, dI/dt = βSI/N − γI, dR/dt = γI.
Solver RK4 ditulis manual di `rk4.py` (tanpa `scipy.integrate`).
Tuning otomatis memakai `scipy.optimize.least_squares` untuk meminimalkan RMSE.
Kondisi awal simulasi = data hari pertama.
""")
    st.dataframe(df.head(10))
