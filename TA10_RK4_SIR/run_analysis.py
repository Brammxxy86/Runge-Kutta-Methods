"""Menjalankan seluruh eksperimen TA-10 dan menyimpan grafik + hasil ke docs/ (dipakai laporan)."""
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rk4 import *

N = 1_000_000
df = load_data("data/covid_sample.csv")
I0, R0 = df.I.iloc[0], df.R.iloc[0]
n = len(df)
res = {}

# --- 1. Euler vs RK4 (dy/dt=0.5y) ---
exact = lambda t: 2*np.exp(0.5*t)
rows=[]
for h in [1.0,0.5,0.1]:
    te,Ye=euler_solver(model_eksponensial,[2],0,5,h,args=(0.5,))
    tr,Yr=rk4_solver(model_eksponensial,[2],0,5,h,args=(0.5,))
    rows.append((h,abs(Ye[-1,0]-exact(5)),abs(Yr[-1,0]-exact(5))))
res["euler_vs_rk4"]=rows
fig,ax=plt.subplots(figsize=(6,3.8))
tt=np.linspace(0,5,200); ax.plot(tt,exact(tt),'k',label="Eksak")
te,Ye=euler_solver(model_eksponensial,[2],0,5,1.0,args=(0.5,)); tr,Yr=rk4_solver(model_eksponensial,[2],0,5,1.0,args=(0.5,))
ax.plot(te,Ye,'o--',label="Euler h=1"); ax.plot(tr,Yr,'s-.',label="RK4 h=1")
ax.set_xlabel("t"); ax.set_ylabel("y"); ax.legend(); ax.grid(alpha=.3); ax.set_title("Euler vs RK4 pada dy/dt = 0.5y")
fig.tight_layout(); fig.savefig("docs/fig_euler_vs_rk4.png",dpi=150); plt.close()

# --- 2. Trial & error manual ---
trial=[(0.20,0.20),(0.30,0.10),(0.45,0.15),(0.38,0.12)]
tr_rows=[]
fig,ax=plt.subplots(figsize=(7,4))
ax.scatter(df.hari,df.I,s=12,c='k',label="Data")
for b,g in trial:
    _,Y=simulasi_sir(b,g,N,I0,R0,n,0.1); e=rmse(Y[:,1],df.I)
    tr_rows.append((b,g,e)); ax.plot(df.hari,Y[:,1],label=f"b={b}, g={g} (RMSE {e:,.0f})")
ax.set_xlabel("Hari"); ax.set_ylabel("Infected aktif"); ax.legend(fontsize=7); ax.grid(alpha=.3); ax.set_title("Trial & error parameter")
fig.tight_layout(); fig.savefig("docs/fig_trial_error.png",dpi=150); plt.close()
res["trial"]=tr_rows

# --- 3. Grid search & least squares ---
gb,gg,ge=grid_search(df,N,(0.1,0.7),(0.05,0.4),n=31,h=0.25)
res["grid"]=(gb,gg)
b,g=fit_curve_fit(df,N,p0=(0.3,0.1),h=0.1)
res["fit"]=(b,g)
_,Y=simulasi_sir(b,g,N,I0,R0,n,0.1)
res["rmse_I"]=rmse(Y[:,1],df.I); res["rmse_R"]=rmse(Y[:,2],df.R)
res["mape_I"]=float(np.mean(np.abs(Y[:,1]-df.I)/df.I)*100)
res["R0"]=b/g; res["periode_infeksi"]=1/g; res["puncak_hari"]=int(np.argmax(Y[:,1])); res["puncak_nilai"]=float(Y[:,1].max())
res["data_puncak"]=float(df.I.max())
# plot akhir
fig,ax=plt.subplots(1,2,figsize=(11,4))
ax[0].scatter(df.hari,df.I,s=14,c='tab:red',label="Data riil"); ax[0].plot(df.hari,Y[:,1],'b',lw=2,label="Simulasi RK4")
ax[0].set_title(f"Infected aktif (RMSE={res['rmse_I']:,.0f})"); ax[0].set_xlabel("Hari"); ax[0].legend(); ax[0].grid(alpha=.3)
ax[1].scatter(df.hari,df.R,s=14,c='tab:green',label="Data riil"); ax[1].plot(df.hari,Y[:,2],'b',lw=2,label="Simulasi RK4")
ax[1].set_title(f"Recovered kumulatif (RMSE={res['rmse_R']:,.0f})"); ax[1].set_xlabel("Hari"); ax[1].legend(); ax[1].grid(alpha=.3)
fig.tight_layout(); fig.savefig("docs/fig_hasil_akhir.png",dpi=150); plt.close()
# residual
fig,ax=plt.subplots(figsize=(7,3.2)); ax.bar(df.hari,Y[:,1]-df.I,color='gray'); ax.axhline(0,c='k',lw=.8)
ax.set_xlabel("Hari"); ax.set_ylabel("Residual (sim - data)"); ax.set_title("Residual infected"); fig.tight_layout(); fig.savefig("docs/fig_residual.png",dpi=150); plt.close()
# sensitivitas h
sh=[]
for h in [1.0,0.5,0.1,0.01]:
    _,Yh=simulasi_sir(b,g,N,I0,R0,n,h); sh.append((h,rmse(Yh[:,1],df.I)))
res["sens_h"]=sh
json.dump(res,open("docs/hasil.json","w"),indent=1,default=float)
print(json.dumps(res,indent=1,default=float))
