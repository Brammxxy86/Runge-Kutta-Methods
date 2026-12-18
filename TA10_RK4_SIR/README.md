# TA-10: Simulasi Sistem Dinamis Data-Driven dengan RK4

**Nama:** Bayu Muhammad Ramadhan | **NIM:** 301240008 | **Kelas:** 5A
Mata Kuliah: Praktikum Pemodelan dan Simulasi

Simulasi model **SIR** dengan solver **Runge-Kutta orde 4 (RK4) manual** (tanpa `scipy.integrate`),
parameter tuning (manual, grid search, least squares), dan aplikasi web Streamlit.

## Struktur
| File | Fungsi |
|---|---|
| `rk4.py` | RK4 & Euler manual, model SIR/logistik, RMSE, grid search, least squares |
| `app.py` | Aplikasi web Streamlit |
| `TA10_RK4_SIR.ipynb` | Notebook: RK4, loading data, tuning, grafik akhir |
| `run_analysis.py` | Menghasilkan grafik & hasil ke `docs/` |
| `data/covid_sample.csv` | Dataset time-series (infected, recovered) |
| `Procfile`, `railway.json` | Konfigurasi deploy Railway |

## Menjalankan di VS Code (lokal)
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py            # buka http://localhost:8501
```
Notebook: buka `TA10_RK4_SIR.ipynb` di VS Code, pilih kernel `.venv`, Run All.

## Ganti dengan dataset Kaggle
Letakkan CSV di `data/`, lalu di `app.py`/notebook ubah path dan nama kolom
(`load_data(path, col_I="kolom_aktif", col_R="kolom_sembuh")`). Atau unggah CSV langsung lewat sidebar aplikasi.

## Deploy ke Railway
1. Push repo ke GitHub. 2. railway.app -> **New Project -> Deploy from GitHub repo**.
3. Railway membaca `railway.json`/`Procfile`. 4. **Settings -> Networking -> Generate Domain**.
