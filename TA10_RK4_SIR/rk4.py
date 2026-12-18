"""
rk4.py - Inti simulasi TA-10 (Pemodelan dan Simulasi)
Implementasi Runge-Kutta orde 4 (RK4) dan Euler SECARA MANUAL
(tanpa scipy.integrate), model SIR, metrik RMSE, dan parameter tuning.

Nama : Bayu Muhammad Ramadhan | NIM : 301240008 | Kelas : 5A
"""
import numpy as np
import pandas as pd


# ----------------------------------------------------------------------
# 1. MODEL PDB
# ----------------------------------------------------------------------
def model_sir(t, y, beta, gamma):
    """Model SIR (dinormalisasi: S + I + R = 1)."""
    S, I, R = y
    N = S + I + R
    dS = -beta * S * I / N
    dI = beta * S * I / N - gamma * I
    dR = gamma * I
    return np.array([dS, dI, dR])


def model_logistik(t, y, r, K):
    """Model pertumbuhan logistik dy/dt = r*y*(1 - y/K)."""
    return np.array([r * y[0] * (1 - y[0] / K)])


def model_eksponensial(t, y, k):
    """dy/dt = k*y  (contoh hand-trace pada modul, solusi eksak y0*e^(kt))."""
    return np.array([k * y[0]])


# ----------------------------------------------------------------------
# 2. SOLVER MANUAL
# ----------------------------------------------------------------------
def euler_step(f, t, y, h, *args):
    return y + h * f(t, y, *args)


def rk4_step(f, t, y, h, *args):
    """Satu langkah RK4 (formula k1..k4 sesuai modul)."""
    k1 = h * f(t, y, *args)
    k2 = h * f(t + h / 2, y + k1 / 2, *args)
    k3 = h * f(t + h / 2, y + k2 / 2, *args)
    k4 = h * f(t + h, y + k3, *args)
    return y + (k1 + 2 * k2 + 2 * k3 + k4) / 6


def _solver(step, f, y0, t0, t_end, h, args):
    n = int(round((t_end - t0) / h))
    t = t0 + h * np.arange(n + 1)
    y0 = np.asarray(y0, dtype=float)
    Y = np.empty((n + 1, y0.size))
    Y[0] = y0
    for i in range(n):
        Y[i + 1] = step(f, t[i], Y[i], h, *args)
    return t, Y


def rk4_solver(f, y0, t0, t_end, h, args=()):
    """Menyelesaikan dy/dt=f(t,y,*args) dengan RK4. Return (t, Y)."""
    return _solver(rk4_step, f, y0, t0, t_end, h, args)


def euler_solver(f, y0, t0, t_end, h, args=()):
    """Pembanding: metode Euler maju."""
    return _solver(euler_step, f, y0, t0, t_end, h, args)


# ----------------------------------------------------------------------
# 3. DATA
# ----------------------------------------------------------------------
def load_data(path_or_buffer, col_waktu=None, col_I="infected", col_R="recovered"):
    """Muat CSV -> DataFrame dengan kolom: hari, I, R (jumlah orang).
    Jika col_waktu None, hari dibuat 0,1,2,... urut baris."""
    df = pd.read_csv(path_or_buffer)
    out = pd.DataFrame()
    out["hari"] = np.arange(len(df)) if col_waktu is None else df[col_waktu]
    out["I"] = pd.to_numeric(df[col_I], errors="coerce")
    out["R"] = pd.to_numeric(df[col_R], errors="coerce") if col_R in df else np.nan
    out = out.dropna(subset=["I"]).reset_index(drop=True)
    out["hari"] = np.arange(len(out))  # t=0 -> data hari pertama
    return out


# ----------------------------------------------------------------------
# 4. SIMULASI SIR TERHADAP DATA + ERROR
# ----------------------------------------------------------------------
def simulasi_sir(beta, gamma, N, I0, R0, n_hari, h=0.1):
    """Jalankan RK4 pada SIR dan ambil nilai pada hari bulat 0..n_hari-1.
    Kondisi awal SAMA PERSIS dengan data hari pertama."""
    y0 = [(N - I0 - R0) / N, I0 / N, R0 / N]
    t, Y = rk4_solver(model_sir, y0, 0, n_hari - 1, h, args=(beta, gamma))
    idx = np.round(np.arange(n_hari) / h).astype(int)
    return t[idx], Y[idx] * N          # kembali ke satuan jumlah orang


def rmse(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def residual_sir(params, df, N, h=0.1, pakai_R=True):
    beta, gamma = params
    I0 = df["I"].iloc[0]
    R0 = df["R"].iloc[0] if pakai_R and df["R"].notna().all() else 0.0
    _, Y = simulasi_sir(beta, gamma, N, I0, R0, len(df), h)
    res = (Y[:, 1] - df["I"].values) / N
    if pakai_R and df["R"].notna().all():
        res = np.concatenate([res, (Y[:, 2] - df["R"].values) / N])
    return res


def grid_search(df, N, beta_rng=(0.05, 1.0), gamma_rng=(0.02, 0.6), n=25, h=0.2):
    """Grid search sederhana meminimalkan RMSE. Return (beta, gamma, rmse)."""
    best = (None, None, np.inf)
    for b in np.linspace(*beta_rng, n):
        for g in np.linspace(*gamma_rng, n):
            e = float(np.sqrt(np.mean(residual_sir((b, g), df, N, h) ** 2)))
            if e < best[2]:
                best = (b, g, e)
    return best


def fit_curve_fit(df, N, p0=(0.3, 0.1), h=0.1):
    """Parameter tuning otomatis memakai scipy.optimize (BUKAN integrate)."""
    from scipy.optimize import least_squares
    sol = least_squares(residual_sir, x0=p0, args=(df, N, h),
                        bounds=([1e-4, 1e-4], [5.0, 5.0]))
    return float(sol.x[0]), float(sol.x[1])
