"""Soru 3 tek başlangıç noktası.
  python main.py                 -> bütün aşamalar
  python main.py --asama test    -> tek aşama
Aşamalar: veri, eda, egit3a, sec, egit3bc, dondur, test, aciklama, dayaniklilik, hata, maliyet, rapor"""
import argparse, json, joblib, time, warnings
from datetime import datetime
import os
os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1"); os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1"); os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
from ortak import *
import pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F

CFG = json.loads((KOK / "config.json").read_text(encoding="utf-8")); DEV = "cuda" if torch.cuda.is_available() else "cpu"
SEN = CFG["senaryolar"]; H1 = pd.Timedelta(hours=1); GR = {"train": "egitim", "val": "dogrulama", "test": "test"}
KLASIK, SINIR, GUNCEL, REF = ["Linear Regression", "SVR", "Random Forest"], ["MLP", "1D-CNN", "LSTM", "GRU"], ["KAN", "TabPFN v2", "TabICL v2", "Chronos-2"], ["Son gözlem", "Mevsimsel naïve"]
STOK = ["Random Forest", *SINIR, "KAN"]; OZ = ["ort", "medyan", "std", "min", "maks"]
mae = lambda y, p: float(np.mean(np.abs(y - p)))


# ------------------------------------------------ veri ve pencereler
def oku():
    p = VERI / "hour.csv"
    if not p.exists():
        import urllib.request, zipfile
        z = VERI / "bike.zip"; VERI.mkdir(parents=True, exist_ok=True)
        if not z.exists(): urllib.request.urlretrieve("https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip", z)
        with zipfile.ZipFile(z) as q: p.write_bytes(q.read("hour.csv"))
    d = pd.read_csv(p); d["t"] = pd.to_datetime(d.dteday) + pd.to_timedelta(d.hr, unit="h"); return d


def seri():
    """Yalnız cnt. casual, registered, instant ve hava sütunları hiçbir girdiye alınmaz."""
    d = oku().sort_values("t"); ham = d.set_index("t").cnt.reindex(pd.date_range("2011-01-01", "2012-12-31 23:00", freq="h")).astype(float); return ham, ham.ffill()


def takvim(ad, ham):
    """Hedefler gözlenmiş saatlerdir; grup hedef saatine göre; t >= B-1. Yardımcı defterin schedule kuralıyla aynıdır."""
    W, h = SEN[ad]["W"], SEN[ad]["h"]; out = []
    for g, k in GR.items():
        B, S = map(pd.Timestamp, CFG["bolme"][k]); hd = ham.index[(ham.index >= B) & (ham.index <= S) & ham.notna()]; o = hd - h * H1; b = o - (W - 1) * H1
        u = (b >= ham.index[0]) & (o >= B - H1 if g != "train" else True); out.append(pd.DataFrame(dict(split=g, window_start=b[u], origin=o[u], target=hd[u])))
    return pd.concat(out, ignore_index=True)


class Pencere:
    def __init__(self, ad):
        self.ad, self.W, self.h = ad, SEN[ad]["W"], SEN[ad]["h"]; self.ham, self.dolu = seri(); self.tk = takvim(ad, self.ham); v = self.dolu.values; w = np.lib.stride_tricks.sliding_window_view(v, self.W)
        s = ((self.tk.window_start - self.ham.index[0]) / H1).astype(int).values; X = w[s].copy(); y = self.ham.loc[self.tk.target].values; self.X, self.y, self.t = {}, {}, {}
        for g in GR: m = (self.tk.split == g).values; self.X[g], self.y[g], self.t[g] = X[m], y[m], pd.DatetimeIndex(self.tk.target[m])
        eg = self.ham[:CFG["bolme"]["egitim"][1]].dropna(); self.mu, self.sd = eg.mean(), eg.std(ddof=0); self.saat_med = eg.groupby(eg.index.hour).median().reindex(range(24)).values


def ozellik(X, t, haric=()):
    """W gecikme (son sütun y(t)) + son 24/168 saat özetleri + hedef takvimi. Hareketli özetler her çağrıda pencereden hesaplanır."""
    P = [X]
    if "ozet" not in haric:
        for n in (24, 168): q = X[:, -n:]; P.append(np.stack([q.mean(1), np.median(q, 1), q.std(1), q.min(1), q.max(1)], 1))
    if "takvim" not in haric: s, g = 2 * np.pi * t.hour.values / 24, 2 * np.pi * t.dayofweek.values / 7; P.append(np.stack([np.sin(s), np.cos(s), np.sin(g), np.cos(g)], 1))
    return np.concatenate(P, 1)


def ozellik_adlari(W, haric=()): return [f"y(t-{W - 1 - k})" if k < W - 1 else "y(t)" for k in range(W)] + ([f"{o}{n}" for n in (24, 168) for o in OZ] if "ozet" not in haric else []) + (["saat_sin", "saat_cos", "gun_sin", "gun_cos"] if "takvim" not in haric else [])


# ------------------------------------------------ modeller
class KANKatman(nn.Module):
    """Kolmogorov-Arnold katmanı (arXiv 2404.19756 fikri, bağımsız uygulama): her kenar SiLU taban + kübik B-spline."""
    def __init__(s, a, b, G=5, k=3, r=3.):
        super().__init__(); h = 2 * r / G; s.k = k; s.register_buffer("g", torch.arange(-k, G + k + 1) * h - r); s.taban = nn.Linear(a, b); s.c = nn.Parameter(torch.randn(b, a, G + k) * .1 / a ** .5)
    def forward(s, x):
        z = x.unsqueeze(-1); g = s.g; B = ((z >= g[:-1]) & (z < g[1:])).to(x.dtype)
        for p in range(1, s.k + 1): B = (z - g[:-p - 1]) / (g[p:-1] - g[:-p - 1]) * B[..., :-1] + (g[p + 1:] - z) / (g[p + 1:] - g[1:-p]) * B[..., 1:]
        return s.taban(F.silu(x)) + torch.einsum("nai,bai->nb", B, s.c)


class Ag(nn.Module):
    def __init__(s, ad, n):
        super().__init__(); s.ad = ad
        if ad == "MLP": s.f = nn.Sequential(nn.Linear(n, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
        elif ad == "1D-CNN": s.f = nn.Sequential(nn.Conv1d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool1d(2), nn.Conv1d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool1d(2), nn.Flatten(), nn.Linear(64 * (n // 4), 1))
        elif ad == "KAN": s.f = nn.Sequential(KANKatman(n, 16), KANKatman(16, 1))
        else: s.r = getattr(nn, ad)(1, 64, batch_first=True); s.o = nn.Linear(64, 1)
    def forward(s, x):
        if s.ad in ("LSTM", "GRU"): return s.o(s.r(x.unsqueeze(-1))[0][:, -1])[:, 0]
        return s.f(x.unsqueeze(1) if s.ad == "1D-CNN" else x)[:, 0]


class Model:
    """Ortak arayüz: fit(X, y, Xval, yval), predict(X). X ham kiralama birimindedir; ölçekleme yalnız eğitimden."""
    def __init__(s, ad, tohum=42, C=None, h=1): s.ad, s.tohum, s.C, s.h, s.bilgi = ad, tohum, C, h, {}
    def olcek(s, X): return ((X - s.m) / s.s).astype(np.float32)
    def fit(s, X, y, Xv=None, yv=None, W=None):
        tohumla(s.tohum); t0 = time.perf_counter(); s.W = W or X.shape[1]
        if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()
        # gecikmeler tek ortak ortalama/sapma ile; ek özellikler sütun bazlı
        s.m, s.s = X.mean(0), X.std(0); s.m[:s.W], s.s[:s.W] = X[:, :s.W].mean(), X[:, :s.W].std(); s.sabit = int((X.std(0) == 0).sum()); s.s[s.s == 0] = 1; s.ym, s.ys = y.mean(), y.std()
        if s.ad in SINIR + ["KAN"]: s._ag(X, y, Xv, yv)
        elif s.ad == "Linear Regression": from sklearn.linear_model import LinearRegression as L; s.f = L().fit(s.olcek(X).astype(float), y)
        elif s.ad == "SVR":
            from sklearn.svm import SVR; from joblib import Parallel, delayed; Z, yz = s.olcek(X), (y - s.ym) / s.ys; Cs = [s.C] if s.C else CFG["klasik"]["SVR"]["C"]
            fs = Parallel(n_jobs=len(Cs), backend="threading")(delayed(lambda c: SVR(kernel="rbf", C=c, epsilon=.1, gamma="scale", cache_size=1000).fit(Z, yz))(c) for c in Cs); sk = [mae(yv, f.predict(s.olcek(Xv)) * s.ys + s.ym) for f in fs] if len(fs) > 1 else [None]
            k = int(np.argmin(sk)) if len(fs) > 1 else 0; s.f, s.C = fs[k], Cs[k]; s.bilgi.update(C=s.C, tarama=dict(zip(map(str, Cs), sk)), destek_vektoru=int(len(s.f.support_)))
        elif s.ad == "Random Forest": from sklearn.ensemble import RandomForestRegressor as R; s.f = R(200, random_state=s.tohum, n_jobs=8).fit(X, y)
        elif s.ad == "TabPFN v2":
            from tabpfn import TabPFNRegressor; from tabpfn.constants import ModelVersion; n = CFG["hazir"][s.ad]["baglam_siniri"]; X, y = X[-n:], y[-n:]
            s.f = TabPFNRegressor.create_default_for_version(ModelVersion.V2, device=DEV, random_state=s.tohum).fit(X, y); s.bilgi["baglam_satiri"] = len(X)
        elif s.ad == "TabICL v2": from tabicl import TabICLRegressor; s.f = TabICLRegressor(checkpoint_version=CFG["hazir"][s.ad]["checkpoint"], device=DEV, random_state=s.tohum, batch_size=1).fit(X, y); s.bilgi["baglam_satiri"] = len(X)
        elif s.ad == "Chronos-2": s._chronos(); s.bilgi["baglam_saat"] = s.W
        s.sure = time.perf_counter() - t0; s.bilgi["sabit_sutun"] = s.sabit; return s
    def _chronos(s): from chronos import Chronos2Pipeline; s.f = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=DEV, dtype=torch.float32); s.q = s.f.quantiles.index(.5)
    def _ag(s, X, y, Xv, yv):
        C = CFG["sinir_agi"]; s.f = Ag(s.ad, X.shape[1]).to(DEV); o = torch.optim.Adam(s.f.parameters(), lr=C["lr"]); T = lambda a: torch.tensor(a, dtype=torch.float32, device=DEV); A, B = T(s.olcek(X)), T((y - s.ym) / s.ys); g = torch.Generator().manual_seed(s.tohum); en, bek, gec = np.inf, 0, []
        for ep in range(1, C["maks_epoch"] + 1):
            s.f.train(); L = 0
            for b in torch.randperm(len(A), generator=g).split(C["batch"]): b = b.to(DEV); l = F.mse_loss(s.f(A[b]), B[b]); o.zero_grad(set_to_none=True); l.backward(); o.step(); L += l.detach() * len(b)
            v = mae(yv, s.predict(Xv)); gec.append(dict(epoch=ep, egitim_mse=float(L) / len(A), val_mae=v))
            if v < en: en, bek, w = v, 0, {k: q.detach().clone() for k, q in s.f.state_dict().items()}; s.bilgi["en_iyi_epoch"] = ep
            else: bek += 1
            if bek >= C["sabir"]: break
        s.f.load_state_dict(w); s.f.eval(); s.bilgi.update(gecmis=gec, parametre=sum(p.numel() for p in s.f.parameters()))
    def predict(s, X, bs=1024):
        if s.ad == "Son gözlem": return X[:, -1].copy()
        if s.ad == "Mevsimsel naïve": return X[:, -1 + s.h - 24].copy()  # y(t+h-24)
        if s.ad in SINIR + ["KAN"]:
            s.f.eval()
            with torch.inference_mode(): return np.concatenate([s.f(torch.tensor(s.olcek(X[i:i + bs]), device=DEV)).cpu().numpy() for i in range(0, len(X), bs)]).astype(float) * s.ys + s.ym
        if s.ad == "Linear Regression": return s.f.predict(s.olcek(X).astype(float))
        if s.ad == "SVR": return s.f.predict(s.olcek(X)) * s.ys + s.ym
        if s.ad == "Random Forest": return s.f.predict(X)
        if s.ad in ("TabPFN v2", "TabICL v2"): return np.concatenate([np.asarray(s.f.predict(X[i:i + bs], output_type="median"), float) for i in range(0, len(X), bs)])
        r = s.f.predict(torch.tensor(X, dtype=torch.float32).unsqueeze(1), prediction_length=s.h, batch_size=256); return np.array([float(q[0, s.q, s.h - 1]) for q in r])
    def sakla(s, yol):
        f = s.f; s.f = {k: v.cpu() for k, v in f.state_dict().items()} if isinstance(f, nn.Module) else (f if s.ad in KLASIK else None); s._gir = getattr(s, "_gir", None) or len(s.m)
        joblib.dump(s, yol, compress=3)
        s.f = f


def ref_model(ad, h): m = Model(ad, h=h); m.f = None; m.sure = 0.; return m


_BELLEK = {}
def yukle(kos, ad, t, P, X=None, y=None):
    """Kaydedilmiş modeli açar. Hazır modeller aynı eğitim bağlamıyla yeniden kurulur (öğrenme yok)."""
    if ad in REF: return ref_model(ad, P.h)
    k = (kos, ad, t)
    if k in _BELLEK: return _BELLEK[k]
    m = joblib.load(MODEL / f"{kos}_{ad.replace(' ', '')}_{t}.pkl")
    if ad in SINIR + ["KAN"]: w = m.f; m.f = Ag(ad, m._gir).to(DEV); m.f.load_state_dict(w); m.f.eval()
    elif ad == "Chronos-2": m._chronos()
    elif ad in GUNCEL: b = m.bilgi, m.sure; m.fit(P.X["train"] if X is None else X, P.y["train"] if y is None else y); m.bilgi, m.sure = b
    _BELLEK[k] = m; return m


def kosu(kos, ad, t, P, X=None, y=None, Xv=None, h=None):
    """Bir modeli eğitir, doğrulama tahminini ve kaydını saklar. kos: 3A, 3B, 3C, 3B+ozellik ..."""
    n = f"{kos}_{ad.replace(' ', '')}_{t}"
    if (SONUC / f"kosular/{n}.json").exists(): return joku(f"kosular/{n}.json")
    X = P.X["train"] if X is None else X; y = P.y["train"] if y is None else y; Xv = P.X["val"] if Xv is None else Xv
    m = Model(ad, t, h=P.h).fit(X, y, Xv, P.y["val"], W=P.W); a = time.perf_counter(); p = m.predict(Xv); ts = time.perf_counter() - a; bel = torch.cuda.max_memory_allocated() / 2**20 if ad in SINIR + GUNCEL else None; m.sakla(MODEL / f"{n}.pkl")
    pd.DataFrame(dict(origin=P.t["val"] - P.h * H1, target=P.t["val"], h=P.h, gercek=P.y["val"], tahmin=p)).to_csv(SONUC / f"kosular/{n}_val.csv", index=False)
    r = dict(kosu=kos, model=ad, tohum=t, val_mae=mae(P.y["val"], p), egitim_satiri=len(X), girdi=X.shape[1], sure_s=m.sure, val_tahmin_s=ts, tepe_gpu_MB=bel, model_MB=(MODEL / f"{n}.pkl").stat().st_size / 2**20, sha256=sha256(MODEL / f"{n}.pkl"), **m.bilgi)
    jyaz(f"kosular/{n}.json", r); print(f"{n:32s} val MAE {r['val_mae']:.2f}  {m.sure:.1f}s + {ts:.1f}s", flush=True); return r


tohumlar = lambda ad: TOHUMLAR if ad in STOK else [42]
val_med = lambda kos, ad: float(np.median([joku(f"kosular/{kos}_{ad.replace(' ', '')}_{t}.json")["val_mae"] for t in tohumlar(ad)]))


def med_tohum(kos, ad): return ortanca_tohum({t: joku(f"kosular/{kos}_{ad.replace(' ', '')}_{t}.json")["val_mae"] for t in tohumlar(ad)})


# ------------------------------------------------ aşamalar
def a_veri():
    d = oku(); ham, dolu = seri(); (SONUC / "kosular").mkdir(exist_ok=True); assert len(d) == 17379 and d.t.is_unique and (d.cnt == d.casual + d.registered).all(); ek = ham.index[ham.isna()]; assert len(ham) == 17544 and len(ek) == 165
    b = pd.DataFrame(dict(eksik_saat=ek)); b["blok"] = (b.eksik_saat.diff() != H1).cumsum(); b["split"] = np.select([ek < "2012-07-01", ek < "2012-10-01"], ["train", "val"], "test"); b.to_csv(SONUC / "eksik_saatler.csv", index=False)
    bek = {"3A": (12979, 2208, 2168), "3B": (12842, 2208, 2168), "3C": (12819, 2185, 2145)}; say, kon, T = {}, {}, {}
    for a in SEN:
        P = Pencere(a); T[a] = P.tk; P.tk.to_csv(SONUC / f"{a}_windows.csv", index=False); say[a] = [len(P.y[g]) for g in GR]; assert tuple(say[a]) == bek[a], say
        g = P.tk; i0 = ((g.origin - ham.index[0]) / H1).astype(int).values; X = np.concatenate([P.X[k] for k in GR])
        kon[a] = dict(son_girdi_origin=bool((X[:, -1] == dolu.values[i0]).all()), ufuk=bool((g.target - g.origin == P.h * H1).all()), pencere=bool((g.origin - g.window_start == (P.W - 1) * H1).all()), hedef_gozlenmis=bool(ham.loc[g.target].notna().all()),
            sinir=all(bool((g[g.split == s].origin >= pd.Timestamp(CFG["bolme"][k][0]) - H1).all()) for s, k in list(GR.items())[1:]), ileri_doldurma_nedensel=bool(all(dolu.iloc[k] == ham.iloc[:k].dropna().iloc[-1] for k in np.where(ham.isna())[0])), girdi_eksik=int(np.isnan(X).sum()))
        assert all(v for k, v in kon[a].items() if k != "girdi_eksik") and kon[a]["girdi_eksik"] == 0
        # gelecek müdahale testi: origin sonrasını bozmak hiçbir pencereyi değiştirmemeli
        rng = np.random.default_rng(0)
        for q in rng.choice(len(g), 200, replace=False): z = ham.copy(); z.iloc[i0[q] + 1:] = -999; assert np.array_equal(z.ffill().values[i0[q] - P.W + 1:i0[q] + 1], X[q])
        kon[a]["gelecek_mudahale_testi"] = "200/200 pencere değişmedi"
    ort = {g: sorted(set.intersection(*[set(t[t.split == g].target) for t in T.values()])) for g in ["val", "test"]}; assert [len(v) for v in ort.values()] == [2185, 2145]
    pd.concat([pd.DataFrame(dict(split=g, target=v)) for g, v in ort.items()]).to_csv(SONUC / "ortak_hedefler.csv", index=False)
    jyaz("veri_denetimi.json", dict(gozlem=len(d), tekrar=int(d.t.duplicated().sum()), duzenli_indeks=len(ham), eksik=len(ek), eksik_blok=int(b.blok.max()), en_uzun_blok=int(b.groupby("blok").size().max()), eksik_grup=b.split.value_counts().to_dict(), sifir_talep=int((ham == 0).sum()), pencere_sayilari=say, ortak={k: len(v) for k, v in ort.items()}, kontroller=kon, cikarilan=["casual", "registered", "instant", "weathersit", "temp", "atemp", "hum", "windspeed"], hour_csv_sha256=sha256(VERI / "hour.csv")))
    ortam_kaydi(["torch", "tabpfn", "tabicl", "chronos-forecasting", "transformers", "scikit-learn", "shap", "statsmodels", "numpy", "pandas", "scipy", "matplotlib"]); print(say)


def ortak_h(g): d = pd.read_csv(SONUC / "ortak_hedefler.csv", parse_dates=["target"]); return pd.DatetimeIndex(d[d.split == g].target)


def a_eda():
    from statsmodels.tsa.seasonal import seasonal_decompose; from statsmodels.tsa.stattools import acf, pacf, adfuller
    plt = stil(); d = oku(); d = d[d.t <= CFG["bolme"]["egitim"][1]]; y = d.cnt; _, dolu = seri(); s = dolu[:CFG["bolme"]["egitim"][1]]; q1, q3 = y.quantile([.25, .75]); GUN = ["Pzt", "Sal", "Çar", "Per", "Cum", "Cmt", "Paz"]; d["gun"] = d.t.dt.dayofweek
    fig, ax = plt.subplots(2, 3, figsize=(11, 5.8)); a = ax.flat; a[0].hist(y, 50, color=RENK[0], ec="white", lw=.3); a[0].axvline(y.median(), color=RENK[1]); a[0].set(title=f"Dağılım (n={len(y):,}), çizgi: medyan".replace(",", "."), xlabel="kiralama / saat", ylabel="saat sayısı")
    for v, r, l in [(1, RENK[0], "iş günü"), (0, RENK[1], "tatil / hafta sonu")]: g = d[d.workingday == v].groupby("hr").cnt; a[1].plot(g.median(), color=r, label=l); a[1].fill_between(range(24), g.quantile(.25), g.quantile(.75), color=r, alpha=.15, lw=0)
    a[1].legend(); a[1].set(title="Saat profili (medyan, IQR)", xlabel="saat", ylabel="kiralama")
    bp = lambda b, k, l, t: (b.boxplot([d[d[k] == v].cnt for v in l], widths=.6, patch_artist=True, flierprops=dict(ms=1.5, mec=GRI), medianprops=dict(color=METIN), boxprops=dict(facecolor="#cce3fd", ec=RENK[0])), b.set(title=t, ylabel="kiralama"))
    bp(a[2], "gun", range(7), "Haftanın günü"); a[2].set_xticks(range(1, 8), GUN); bp(a[3], "holiday", [0, 1], "Resmî tatil"); a[3].set_xticks([1, 2], ["hayır", "evet"]); bp(a[4], "mnth", range(1, 13), "Ay (2011–Haz 2012)")
    k = d[["cnt", "hr", "gun", "workingday", "holiday", "mnth", "temp", "hum", "windspeed", "weathersit"]].corr(method="spearman"); isi_tablosu(a[5], k, ["cnt", "saat", "gün", "iş günü", "tatil", "ay", "sıcaklık", "nem", "rüzgâr", "hava"], ["cnt", "saat", "gün", "iş günü", "tatil", "ay", "sıcaklık", "nem", "rüzgâr", "hava"], "{:.1f}", "RdBu_r", -1, 1); a[5].set_title("Spearman korelasyonu (yalnız EDA)"); kaydet(fig, "eda_profil.png")
    r = seasonal_decompose(s, period=24, model="additive"); fig, ax = plt.subplots(4, 1, figsize=(10, 5.6)); u = slice("2012-05-01", "2012-05-28")
    for b, (v, t) in zip(ax, [(s, "Gözlem"), (r.trend, "Eğilim"), (r.seasonal[u], "Mevsimsel (24 saat, 4 hafta)"), (r.resid, "Artık")]): b.plot(v, lw=.6 if len(v) > 1000 else 1.2); b.set_title(t)
    kaydet(fig, "eda_ayristirma.png"); A, Pp = acf(s, nlags=168), pacf(s, nlags=168); fig, ax = plt.subplots(2, 1, figsize=(10, 3.8), sharex=True); g = 1.96 / len(s) ** .5
    for b, v, t in zip(ax, [A, Pp], ["ACF", "PACF"]): b.vlines(range(1, 169), 0, v[1:], color=RENK[0], lw=1.3); b.axhspan(-g, g, color=GRI, alpha=.5, lw=0); b.set_title(f"{t} (eğitim, n={len(s)})"); b.set_xticks(range(0, 169, 24))
    ax[1].set_xlabel("gecikme (saat)"); kaydet(fig, "eda_acf.png"); ad = adfuller(s, autolag="AIC"); var = lambda x: float(np.nanvar(x)); ok = r.resid.notna()
    jyaz("eda_ozet.json", dict(n=len(y), ortalama=y.mean(), medyan=y.median(), std=y.std(), q1=q1, q3=q3, iqr=q3 - q1, min=y.min(), maks=y.max(), uc_ust_sinir=q3 + 1.5 * (q3 - q1), uc_sayi=int((y > q3 + 1.5 * (q3 - q1)).sum()), carpiklik=y.skew(), acf={k: A[k] for k in [1, 2, 12, 23, 24, 25, 48, 167, 168]}, pacf={k: Pp[k] for k in [1, 2, 23, 24, 25, 168]},
        adf=dict(istatistik=ad[0], p=ad[1], gecikme=ad[2], n=ad[3], kritik=ad[4]), mevsim_gucu=1 - var(r.resid[ok]) / var((r.seasonal + r.resid)[ok]), egilim_gucu=1 - var(r.resid[ok]) / var((r.trend + r.resid)[ok]), yil_ayni_ay={f"{yil}": d[(d.yr == yil - 2011) & (d.mnth <= 6)].cnt.mean() for yil in [2011, 2012]}, korelasyon_cnt=k.cnt.to_dict(),
        yogun_saatler=sorted(d.groupby("hr").cnt.mean().nlargest(6).index.tolist())))


def a_egit3a():
    P = Pencere("3A")
    for ad in KLASIK + SINIR + GUNCEL:
        for t in tohumlar(ad): kosu("3A", ad, t, P)


def a_sec():
    P = Pencere("3A"); s = {ad: val_med("3A", ad) for ad in KLASIK + SINIR + GUNCEL}; s.update({r: mae(P.y["val"], ref_model(r, 1).predict(P.X["val"])) for r in REF}); tem = {g: min(l, key=s.get) for g, l in [("klasik", KLASIK), ("sinir", SINIR), ("guncel", GUNCEL)]}
    jyaz("temsilciler.json", dict(kural="3A doğrulama MAE (üç tohum varsa medyan) en düşük", dogrulama_mae=s, temsilci=tem)); print(s, tem)
    n = CFG["hazir"]["TabPFN v2"]["baglam_siniri"]
    for t in tohumlar(tem["klasik"]): kosu("3A-son10000", tem["klasik"], t, P, X=P.X["train"][-n:], y=P.y["train"][-n:])


def tem(): return list(joku("temsilciler.json")["temsilci"].values())


def a_egit3bc():
    for a in ["3B", "3C"]:
        P = Pencere(a)
        for ad in dict.fromkeys(tem() + (KLASIK + ["MLP"] if a == "3B" else [])):
            for t in tohumlar(ad): kosu(a, ad, t, P)
    P = Pencere("3B"); ek = min(KLASIK, key=lambda m: val_med("3B", m)); Z = lambda h, g: ozellik(P.X[g], P.t[g], h)
    for kos, h, ml in [("3B+ozellik", (), [ek, "MLP"]), ("3B+ozellik-takvim", ("takvim",), [ek]), ("3B+ozellik-ozet", ("ozet",), [ek])]:
        for ad in ml:
            for t in tohumlar(ad): kosu(kos, ad, t, P, X=Z(h, "train"), Xv=Z(h, "val"))
    jyaz("en_iyi_klasik_3B.json", dict(model=ek, dogrulama={m: val_med("3B", m) for m in KLASIK}))


def a_dondur():
    if (SONUC / "test_plani.json").exists(): return print("test planı zaten sabit")
    k = [joku(f"kosular/{p.name}") for p in sorted((SONUC / "kosular").glob("*.json"))]; rng = np.random.default_rng(CFG["aciklama"]["tohum"]); o = ortak_h("test"); g0, g1 = CFG["aciklama"]["gunduz"]; hed = []
    for ay in [10, 11, 12]:
        for gun in [True, False]: q = o[(o.month == ay) & (((o.hour >= g0) & (o.hour <= g1)) == gun)]; hed += [str(q[i]) for i in sorted(rng.choice(len(q), CFG["aciklama"]["ay_basina"], replace=False))]
    assert len(set(hed)) == 48
    jyaz("test_plani.json", dict(tarih=datetime.now().isoformat(timespec="seconds"), config=CFG, config_sha256=sha256(KOK / "config.json"), main_sha256=sha256(KOK / "main.py"), temsilciler=joku("temsilciler.json"), en_iyi_klasik_3B=joku("en_iyi_klasik_3B.json"), kosular=[{q: r.get(q) for q in ["kosu", "model", "tohum", "val_mae", "C", "en_iyi_epoch", "baglam_satiri", "baglam_saat", "sha256"]} for r in k],
        ortanca_tohum={f"{r['kosu']}|{r['model']}": med_tohum(r["kosu"], r["model"]) for r in k}, aciklama_hedefleri=hed, yogun_saatler=joku("eda_ozet.json")["yogun_saatler"], ana_olcut="MAE")); print("test planı sabitlendi")


def kilit():
    p = joku("test_plani.json"); assert p["config_sha256"] == sha256(KOK / "config.json")
    for r in p["kosular"]: assert sha256(MODEL / f"{r['kosu']}_{r['model'].replace(' ', '')}_{r['tohum']}.pkl") == r["sha256"], r
    return p


def olc(y, p, ref=None):
    e = p - y; ss = ((y - y.mean()) ** 2).sum(); r = dict(n=len(y), MAE=np.abs(e).mean(), RMSE=(e ** 2).mean() ** .5, R2=1 - (e ** 2).sum() / ss if ss else None, sMAPE=200 * np.mean(np.divide(np.abs(e), np.abs(y) + np.abs(p), out=np.zeros(len(y)), where=(np.abs(y) + np.abs(p)) > 0)), negatif=int((p < 0).sum()), MAE_kirpilmis=np.abs(p.clip(0) - y).mean())
    if ref is not None: r["kazanc"] = 100 * (mae(y, ref) - r["MAE"]) / mae(y, ref)
    return r


HARIC = {"3B+ozellik": (), "3B+ozellik-takvim": ("takvim",), "3B+ozellik-ozet": ("ozet",)}
def girdi(kos, P, X, t): return ozellik(X, t, HARIC[kos]) if kos in HARIC else X


def a_test():
    pl = kilit(); T, M = [], []; Ps = {a: Pencere(a) for a in SEN}; ort = ortak_h("test")
    for kos in sorted({r["kosu"] for r in pl["kosular"]}):
        P = Ps[kos[:2]]; X, y, t = P.X["test"], P.y["test"], P.t["test"]; mn = ref_model(REF[1], P.h).predict(X); io = t.isin(ort); L = [(r["model"], r["tohum"]) for r in pl["kosular"] if r["kosu"] == kos] + ([(r, "deterministik") for r in REF] if kos in SEN else [])
        for ad, th in L:
            if kos.endswith("10000"): n = CFG["hazir"]["TabPFN v2"]["baglam_siniri"]; m = yukle(kos, ad, th, P, P.X["train"][-n:], P.y["train"][-n:])
            else: m = yukle(kos, ad, th, P)
            p = m.predict(girdi(kos, P, X, t)); T.append(pd.DataFrame(dict(kosu=kos, model=ad, tohum=th, origin=t - P.h * H1, target=t, h=P.h, gercek=y, tahmin=p))); M.append(dict(kosu=kos, model=ad, tohum=th, **olc(y, p, mn), **{f"ortak_{k}": v for k, v in olc(y[io], p[io], mn[io]).items()})); print(f"{kos:20s}{ad:20s}{th!s:14s} MAE {M[-1]['MAE']:.2f}", flush=True)
            if ad in GUNCEL[1:]: _BELLEK.clear(); torch.cuda.empty_cache()
    T = pd.concat(T); f = SONUC / "tahminler_test.csv"; T.to_csv(f if not f.exists() else SONUC / "tahminler_test_tekrar.csv", index=False); d = pd.DataFrame(M); d.to_csv(SONUC / "test_metrikleri.csv", index=False); oz = {}
    for (k, m), g in d.groupby(["kosu", "model"], sort=False): oz[f"{k}|{m}"] = {c: ozet(g[c]) for c in ["MAE", "RMSE", "R2", "sMAPE", "kazanc", "negatif", "MAE_kirpilmis", "ortak_MAE", "ortak_RMSE", "ortak_R2", "ortak_kazanc"]}
    jyaz("test_ozet.json", oz)
    # gün bloklu önyükleme: ortanca koşu ile mevsimsel naïve arasındaki MAE farkı
    rng = np.random.default_rng(2026); bo = {}
    for kos in SEN:
        g = T[T.kosu == kos]; r = g[g.model == REF[1]].set_index("target"); gun = r.index.normalize(); ug = gun.unique()
        for ad in g.model.unique():
            if ad == REF[1]: continue
            q = g[g.model == ad]; q = q[q.tohum == pl["ortanca_tohum"].get(f"{kos}|{ad}", "deterministik")].set_index("target"); f = ((r.tahmin - r.gercek).abs() - (q.tahmin - q.gercek).abs()); a = f.groupby(gun).agg(["sum", "size"]).values; s = rng.integers(0, len(ug), (5000, len(ug))); b = a[s, 0].sum(1) / a[s, 1].sum(1); bo[f"{kos}|{ad}"] = dict(kazanc_MAE=f.mean(), ga95=np.percentile(b, [2.5, 97.5]))
    jyaz("onyukleme.json", bo)


def test_tah(): d = pd.read_csv(SONUC / "tahminler_test.csv", parse_dates=["origin", "target"]); d["tohum"] = d.tohum.astype(str); return d


BLOK = {"son 6 saat": (0, 5), "önceki gün (t-26…t-21)": (21, 26), "en eski 6 saat": (162, 167)}
def doldur(X, t, P, a, b):
    """Gecikme a..b (0 = t) eğitimdeki saat medyanıyla değiştirilir."""
    Z = X.copy(); o = (t - P.h * H1).hour.values
    for l in range(a, b + 1): Z[:, P.W - 1 - l] = P.saat_med[(o - l) % 24]
    return Z


def a_aciklama():
    import shap
    pl = kilit(); P = Pencere("3B"); C = CFG["aciklama"]; t = P.t["test"]; hed = pd.DatetimeIndex(pl["aciklama_hedefleri"]); ix = t.get_indexer(hed); assert (ix >= 0).all(); X, y, tt = P.X["test"][ix], P.y["test"][ix], t[ix]; med = lambda kos, ad: pl["ortanca_tohum"][f"{kos}|{ad}"]; ek = pl["en_iyi_klasik_3B"]["model"]; S = []; ayr = []; rng = np.random.default_rng(C["tohum"])
    adlar = [l for l in range(6, 157) if not any(l <= b and l + 5 >= a for a, b in BLOK.values())]; rl = rng.choice(adlar, (C["rastgele_blok_tekrar"], 48))
    for kos, ad in [("3B", a) for a in tem()] + [("3B+ozellik", ek)]:
        m = yukle(kos, ad, med(kos, ad), P); f = lambda Z, u: m.predict(girdi(kos, P, Z, u)); p = f(X, tt); e = np.abs(p - y); K = {b: f(doldur(X, tt, P, *v), tt) for b, v in BLOK.items()}
        Z = np.concatenate([np.concatenate([doldur(X[[i]], tt[[i]], P, l, l + 5) for i, l in enumerate(r)]) for r in rl]); R = f(Z, tt.append([tt] * (len(rl) - 1))).reshape(len(rl), 48); rd, rm = np.abs(R - p).mean(0), (np.abs(R - y) - e).mean(0)
        for b, q in K.items(): S.append(dict(kosu=kos, model=ad, blok=b, mutlak_degisim=np.abs(q - p).mean(), MAE_farki=(np.abs(q - y) - e).mean())); ayr.append(pd.DataFrame(dict(kosu=kos, model=ad, blok=b, target=tt, gercek=y, tahmin=p, kapali_tahmin=q)))
        S.append(dict(kosu=kos, model=ad, blok="rastgele 6 saat", mutlak_degisim=rd.mean(), MAE_farki=rm.mean()))
        for s in S[-4:-1]: s["kontrole_gore_MAE"] = s["MAE_farki"] - rm.mean(); s["kontrole_gore_degisim"] = s["mutlak_degisim"] - rd.mean()
        if ad in GUNCEL[1:]: _BELLEK.clear(); torch.cuda.empty_cache()
    b = pd.DataFrame(S); b.to_csv(SONUC / "blok_kapatma.csv", index=False); pd.concat(ayr).to_csv(SONUC / "blok_kapatma_hedef.csv", index=False); print(b.round(2).to_string())
    # permütasyon: ilişkili gecikme grupları birlikte karıştırılır (tüm test)
    m = yukle("3B", ek, med("3B", ek), P); XT, yT = P.X["test"], P.y["test"]; t0 = mae(yT, m.predict(XT)); G = {"t…t-5": (0, 5), "t-6…t-20": (6, 20), "t-21…t-26 (önceki gün)": (21, 26), "t-27…t-68": (27, 68), "t-69…t-74 (3 gün)": (69, 74), "t-75…t-140": (75, 140), "t-141…t-146 (6 gün)": (141, 146), "t-147…t-161": (147, 161), "t-162…t-167 (hafta)": (162, 167)}; pr = []
    for g, (a_, b_) in G.items():
        r = []
        for _ in range(C["permutasyon_tekrar"]): Z = XT.copy(); k = slice(P.W - 1 - b_, P.W - a_); Z[:, k] = XT[rng.permutation(len(XT))][:, k]; r.append(mae(yT, m.predict(Z)) - t0)
        pr.append(dict(model=ek, grup=g, gecikme_sayisi=b_ - a_ + 1, MAE_artisi=np.mean(r), std=np.std(r, ddof=1)))
    pr = pd.DataFrame(pr); pr.to_csv(SONUC / "permutasyon.csv", index=False); print(pr.round(2).to_string())
    # Integrated Gradients
    ad = tem()[1]; m = yukle("3B", ad, med("3B", ad), P); o = (tt - H1).hour.values; B = np.stack([P.saat_med[(o - (P.W - 1 - k)) % 24] for k in range(P.W)], 1); zx, zb = [torch.tensor(m.olcek(q), dtype=torch.float32, device=DEV) for q in (X, B)]; T_ = torch.zeros_like(zx); n = C["ig_adim"]
    with torch.backends.cudnn.flags(enabled=False):
        for s in (np.arange(n) + .5) / n: z = (zb + float(s) * (zx - zb)).requires_grad_(True); T_ += torch.autograd.grad(m.f(z).sum(), z)[0] / n
    ig = ((zx - zb) * T_).detach().cpu().numpy() * m.ys; fark = m.predict(X) - m.predict(B); hata = ig.sum(1) - fark; pd.DataFrame(ig, index=tt, columns=ozellik_adlari(P.W, ("ozet", "takvim"))).to_csv(SONUC / "integrated_gradients.csv"); lag = np.arange(P.W)[::-1]; ia = np.abs(ig).mean(0)
    jyaz("ig_ozet.json", dict(model=ad, tohum=m.tohum, adim=n, ort_mutlak_fark=np.abs(fark).mean(), ort_mutlak_tamlik_hatasi=np.abs(hata).mean(), maks_tamlik_hatasi=np.abs(hata).max(), pay={k: ia[(lag >= a_) & (lag <= b_)].sum() / ia.sum() for k, (a_, b_) in BLOK.items()}, ilk10=[(int(lag[k]), ia[k]) for k in np.argsort(-ia)[:10]]))
    # TreeSHAP: arka plan eğitimden
    m = yukle("3B", "Random Forest", med("3B", "Random Forest"), P); bg = P.X["train"][rng.choice(len(P.X["train"]), C["shap_arka_plan"], replace=False)]; ex = shap.TreeExplainer(m.f, data=bg, feature_perturbation="interventional"); sv = ex.shap_values(X, check_additivity=False); si = np.abs(sv).mean(0); ta = np.abs(sv.sum(1) + ex.expected_value - m.predict(X)).max(); ad10 = np.argsort(-si)[:10]; N = ozellik_adlari(P.W, ("ozet", "takvim")); pd.DataFrame(sv, index=tt, columns=N).to_csv(SONUC / "shap_rf.csv"); jyaz("shap_ozet.json", dict(model="Random Forest", tohum=m.tohum, tamlik_hatasi=ta, ilk10=[(N[k], si[k]) for k in ad10]))
    plt = stil(); fig, ax = plt.subplots(1, 3, figsize=(12, 3.6)); q = ax[0].barh([N[k] for k in ad10], si[ad10], color=RENK[0]); ax[0].invert_yaxis(); ax[0].set(title="TreeSHAP ilk 10 (RF, n=48)", xlabel="ort. |SHAP| (kiralama)"); ax[1].plot(-lag, ia, lw=1.2); ax[1].set(title=f"Integrated Gradients ({ad}, n=48)", xlabel="gecikme (saat, 0 = t)", ylabel="ort. |katkı|"); ax[1].set_xticks(range(-168, 1, 24)); ax[2].barh(pr.grup, pr.MAE_artisi, xerr=pr["std"], color=RENK[0], error_kw=dict(lw=1, ecolor=IKINCIL)); ax[2].invert_yaxis(); ax[2].set(title=f"Grup permütasyonu ({ek}, n=2168)", xlabel="MAE artışı"); kaydet(fig, "aciklama.png")
    fig, ax = plt.subplots(figsize=(9, 3)); bl = list(BLOK) + ["rastgele 6 saat"]; g = b[b.kosu == "3B"]
    for k, ad in enumerate(tem()): ax.bar(np.arange(4) + (k - 1) * .26, g[g.model == ad].set_index("blok").loc[bl].MAE_farki, .24, color=RENK[k], label=ad)
    ax.axhline(0, color=GRI); ax.set_xticks(range(4), bl); ax.legend(); ax.set(title="Blok kapatmada MAE artışı (3B, n=48)", ylabel="ΔMAE (kiralama)"); kaydet(fig, "blok.png")


def bozuk_pencereler(P):
    """Bozulma seri düzeyinde bir kez üretilir; bütün yöntemler aynı pencereyi alır. Eksikler yalnız pencere içi geçmişten dolar."""
    D = CFG["dayaniklilik"]; ham = P.ham.values; sd = P.ham[:CFG["bolme"]["egitim"][1]].std(); o = ((P.t["test"] - P.h * H1 - P.ham.index[0]) / H1).astype(int); g = np.stack([o - (P.W - 1 - k) for k in range(P.W)], 1); sa = P.ham.index.hour.values[g]; ilk = g.min(); out = {}; kay = {}
    def kur(v):
        X = v[g]; n = np.arange(P.W); son = np.maximum.accumulate(np.where(np.isnan(X), -1, n), 1); Z = np.where(son >= 0, np.take_along_axis(X, son.clip(0), 1), P.saat_med[sa]); return Z
    for r in D["eksik"]: rng = np.random.default_rng([D["tohum"], int(r * 100)]); v = ham.copy(); q = np.where(~np.isnan(v[ilk:]))[0] + ilk; s = rng.choice(q, round(r * len(q)), replace=False); v[s] = np.nan; out[f"eksik %{r * 100:.0f}"] = kur(v); kay[f"eksik %{r * 100:.0f}"] = [str(P.ham.index[i]) for i in sorted(s)]
    for r in D["gurultu"]: rng = np.random.default_rng([D["tohum"], 1000 + int(r * 100)]); out[f"gürültü %{r * 100:.0f}"] = kur((ham + rng.normal(0, r * sd, len(ham))).clip(0))
    return out, kay


def a_dayaniklilik():
    pl = kilit(); P = Pencere("3B"); y = P.y["test"]; B, kay = bozuk_pencereler(P); jyaz("bozulma_kaydi.json", dict(ayar=CFG["dayaniklilik"], egitim_std=P.ham[:CFG["bolme"]["egitim"][1]].std(), maskelenen=kay)); S = []; T = []
    for ad in tem() + REF:
        th = pl["ortanca_tohum"].get(f"3B|{ad}", "deterministik"); m = yukle("3B", ad, th, P); t0 = mae(y, m.predict(P.X["test"]))
        for k, Z in B.items(): p = m.predict(Z); S.append(dict(model=ad, tohum=th, bozulma=k, temiz_MAE=t0, bozuk_MAE=mae(y, p), MAE_farki=mae(y, p) - t0)); T.append(pd.DataFrame(dict(model=ad, tohum=th, bozulma=k, target=P.t["test"], gercek=y, tahmin=p)))
        if ad in GUNCEL[1:]: _BELLEK.clear(); torch.cuda.empty_cache()
    s = pd.DataFrame(S); s.to_csv(SONUC / "dayaniklilik.csv", index=False); pd.concat(T).to_csv(SONUC / "dayaniklilik_tahminleri.csv", index=False); print(s.round(2).to_string())


def a_hata():
    from statsmodels.tsa.stattools import acf
    pl = joku("test_plani.json"); d = test_tah(); yg = pl["yogun_saatler"]; med = lambda k, a: str(pl["ortanca_tohum"].get(f"{k}|{a}", "deterministik")); d = d[d.kosu.isin(SEN)]; d = d[[t == med(k, m) for k, m, t in zip(d.kosu, d.model, d.tohum)]].copy(); d["e"] = d.tahmin - d.gercek; ham, _ = seri(); D = []
    P = Pencere("3B"); tt = oku().set_index("t").holiday
    for (k, m), g in d.groupby(["kosu", "model"], sort=False):
        t = g.target.dt; L = {"Ekim": t.month == 10, "Kasım": t.month == 11, "Aralık": t.month == 12, "hafta içi": t.dayofweek < 5, "hafta sonu": t.dayofweek >= 5, "yoğun saat": t.hour.isin(yg), "diğer saat": ~t.hour.isin(yg)}
        D += [dict(kosu=k, model=m, dilim=l, n=int(s.sum()), MAE=g.e[s].abs().mean(), yanlilik=g.e[s].mean()) for l, s in L.items()]
    D = pd.DataFrame(D); D.to_csv(SONUC / "donem_hatalari.csv", index=False); print(D[D.kosu == "3B"].pivot(index="dilim", columns="model", values="MAE").round(1).to_string())
    don = {"Eğitim": ham[:"2012-06-30 23:00"], "Doğrulama": ham["2012-07-01":"2012-09-30 23:00"], "Ekim": ham["2012-10"], "Kasım": ham["2012-11"], "Aralık": ham["2012-12"], "Ekim 2011": ham["2011-10"], "Kasım 2011": ham["2011-11"], "Aralık 2011": ham["2011-12"]}; pd.DataFrame({k: dict(n=v.count(), medyan=v.median(), IQR=v.quantile(.75) - v.quantile(.25), ortalama=v.mean()) for k, v in don.items()}).T.to_csv(SONUC / "dagilim_degisimi.csv")
    b = d[d.kosu == "3B"]; en = min(tem(), key=lambda a: val_med("3B", a)); w = b[b.model == en].sort_values("target"); z = w.reindex(w.e.abs().sort_values(ascending=False).index).head(5).copy(); z["onceki_gun"] = [ham.get(q - 24 * H1) for q in z.target]; z["gecen_hafta"] = [ham.get(q - 168 * H1) for q in z.target]; z["tatil"] = [int(tt.get(q, 0)) for q in z.target]; h = oku().set_index("t").weathersit; z["hava_kodu_sonradan"] = [int(h[q]) for q in z.target]; z.to_csv(SONUC / "en_buyuk_hatalar.csv", index=False); print(en); print(z[["target", "gercek", "tahmin", "onceki_gun", "gecen_hafta", "tatil", "hava_kodu_sonradan"]].to_string())
    s = w.set_index("target").e.reindex(pd.date_range("2012-10-01", "2012-12-31 23:00", freq="h")); A = acf(s, nlags=168, missing="conservative"); jyaz("artik_acf.json", dict(model=en, acf={k: A[k] for k in [1, 2, 3, 24, 48, 168]}))
    plt = stil(); fig, ax = plt.subplots(figsize=(11, 3)); q = slice("2012-11-12", "2012-11-18"); g = w.set_index("target")[q]; ax.plot(g.gercek, color=METIN, lw=1.6, label="gerçek")
    for k, a in enumerate(tem()): ax.plot(b[b.model == a].set_index("target").tahmin.sort_index()[q], color=RENK[k], lw=1.3, label=a)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(.5, -.12)); ax.set(title="Bir hafta: 12–18 Kasım 2012 (3B, 1 saat sonrası)", ylabel="kiralama / saat"); kaydet(fig, "hafta.png")
    fig, ax = plt.subplots(1, 2, figsize=(12, 2.9), width_ratios=[1.6, 1]); m = w.assign(s=w.target.dt.hour, g=w.target.dt.dayofweek, a=w.e.abs()).pivot_table(index="g", columns="s", values="a"); im = ax[0].imshow(m, aspect="auto"); ax[0].grid(False); ax[0].set_yticks(range(7), ["Pzt", "Sal", "Çar", "Per", "Cum", "Cmt", "Paz"]); ax[0].set(title=f"{en}: ort. mutlak hata (3B, n={len(w)})", xlabel="hedef saat"); fig.colorbar(im, ax=ax[0], label="kiralama"); ax[1].vlines(range(1, 169), 0, A[1:], color=RENK[0], lw=1.2); ax[1].axhspan(-1.96 / len(w) ** .5, 1.96 / len(w) ** .5, color=GRI, alpha=.5, lw=0); ax[1].set_xticks(range(0, 169, 24)); ax[1].set(title="Artık ACF", xlabel="gecikme (saat)"); kaydet(fig, "hata.png")
    fig, ax = plt.subplots(figsize=(9, 3.6)); oz = joku("test_ozet.json"); L = sorted([a for a in REF + KLASIK + SINIR + GUNCEL], key=lambda a: oz[f"3A|{a}"]["MAE"]["ortalama"]); v = [oz[f"3A|{a}"]["MAE"] for a in L]; ax.barh(L, [q["ortalama"] for q in v], xerr=[q["std"] or 0 for q in v], color=[GRI if a in REF else RENK[0] for a in L], error_kw=dict(lw=1, ecolor=IKINCIL)); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    for i, q in enumerate(v): ax.text(q["ortalama"] + (q["std"] or 0) + 1, i, f"{q['ortalama']:.1f}", va="center", fontsize=8)
    ax.set(title="3A test MAE (n=2168; çubuk: 3 tohum ort. ± std)", xlabel="MAE (kiralama)"); kaydet(fig, "mae_3a.png")
    fig, ax = plt.subplots(1, 5, figsize=(12, 2.5))
    for x, a in zip(ax, SINIR + ["KAN"]):
        for c, t in zip(RENK, TOHUMLAR): g = pd.DataFrame(joku(f"kosular/3A_{a}_{t}.json")["gecmis"]); x.plot(g.epoch, g.val_mae, color=c, label=str(t))
        x.set(title=a, xlabel="epoch")
    ax[0].set_ylabel("doğrulama MAE"); ax[0].legend(title="tohum"); kaydet(fig, "egriler.png")


def a_maliyet():
    kilit(); P = Pencere("3A"); R = []; X = P.X["val"]; torch.use_deterministic_algorithms(False)
    for ad in KLASIK + SINIR + GUNCEL:
        t = med_tohum("3A", ad); m = yukle("3A", ad, t, P); agir = ad in GUNCEL[1:]; r = dict(model=ad, tohum=t, cihaz="GPU" if ad in SINIR + GUNCEL else "CPU"); k = [joku(f"kosular/3A_{ad.replace(' ', '')}_{q}.json") for q in tohumlar(ad)]; torch.cuda.reset_peak_memory_stats()
        for b in [1, 256]: r[f"b{b}_medyan_ms"], r[f"b{b}_p95_ms"] = gecikme(lambda: m.predict(X[:b]), 10 if agir else 50, 2 if agir else 10, cuda=r["cihaz"] == "GPU")
        r.update(ms_ornek_b256=r["b256_medyan_ms"] / 256, kurulum_s=np.mean([q["sure_s"] for q in k]), tepe_gpu_MB=torch.cuda.max_memory_allocated() / 2**20 if r["cihaz"] == "GPU" else None, model_MB={"TabPFN v2": 44, "TabICL v2": 114, "Chronos-2": 478}.get(ad, k[0]["model_MB"]), parametre=k[0].get("parametre"), baglam=k[0].get("baglam_satiri") or k[0].get("baglam_saat")); R.append(r); print(r, flush=True); _BELLEK.clear(); torch.cuda.empty_cache()
    pd.DataFrame(R).to_csv(SONUC / "maliyet.csv", index=False)


def a_rapor():
    import rapor; rapor.uret()


ASAMA = dict(veri=a_veri, eda=a_eda, egit3a=a_egit3a, sec=a_sec, egit3bc=a_egit3bc, dondur=a_dondur, test=a_test, aciklama=a_aciklama, dayaniklilik=a_dayaniklilik, hata=a_hata, maliyet=a_maliyet, rapor=a_rapor)
if __name__ == "__main__":
    warnings.filterwarnings("ignore"); ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--asama", nargs="*", choices=list(ASAMA)); a = ap.parse_args()
    for k in a.asama or ASAMA: print(f"== {k}", flush=True); tohumla(42); ASAMA[k]()
