"""Üç projede ortak yardımcılar: tohum, kayıt, özet istatistik, gecikme ölçümü, grafik stili."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import csv, hashlib, json, platform, random, sys, time
from datetime import datetime
from importlib import metadata
from pathlib import Path
import numpy as np

KOK = Path(__file__).resolve().parent
SONUC, MODEL, SEKIL = KOK / "results", KOK / "models", KOK / "figures"
for _d in (SONUC, MODEL, SEKIL):
    _d.mkdir(exist_ok=True)
VERI = Path(os.environ.get("YSA_VERI", KOK / "data"))
TOHUMLAR = [42, 123, 2026]


def tohumla(s, deterministik=True):
    import torch
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = deterministik
    torch.use_deterministic_algorithms(deterministik, warn_only=True)


def sha256(yol):
    h = hashlib.sha256()
    with open(yol, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class _Enc(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, np.integer): return int(o)
        if isinstance(o, np.floating): return float(o)
        if isinstance(o, np.bool_): return bool(o)
        if isinstance(o, np.ndarray): return o.tolist()
        if isinstance(o, Path): return str(o)
        return super().default(o)


def jyaz(ad, veri):
    p = SONUC / ad
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(veri, ensure_ascii=False, indent=1, cls=_Enc), encoding="utf-8")


def joku(ad):
    return json.loads((SONUC / ad).read_text(encoding="utf-8"))


def ozet(v):
    """Üç tohum özeti. Standart sapma örnek standart sapmasıdır (ddof=1)."""
    v = np.asarray(v, float)
    q1, q3 = np.percentile(v, [25, 75])
    return dict(n=len(v), ortalama=v.mean(), std=v.std(ddof=1) if len(v) > 1 else None,
                medyan=np.median(v), iqr=q3 - q1, min=v.min(), maks=v.max())


def ortanca_tohum(skor):
    """{tohum: doğrulama skoru} -> skoru ortanca olan tohum."""
    s = sorted(skor, key=lambda k: (skor[k], k))
    return s[len(s) // 2]


def ortam_kaydi(paketler):
    import torch
    r = dict(tarih=datetime.now().isoformat(timespec="seconds"), python=sys.version.split()[0],
             isletim=platform.platform(), islemci=platform.processor(), cuda=torch.version.cuda,
             gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
             gpu_bellek_GB=round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1) if torch.cuda.is_available() else None)
    r["paketler"] = {}
    for p in paketler:
        try: r["paketler"][p] = metadata.version(p)
        except metadata.PackageNotFoundError: r["paketler"][p] = None
    jyaz("ortam.json", r)
    return r


def gecikme(fn, tekrar=100, isinma=20, cuda=True):
    """Isınma sonrası medyan ve p95 (ms). GPU'da her ölçümde senkronizasyon yapılır."""
    import torch
    s = (lambda: torch.cuda.synchronize()) if cuda and torch.cuda.is_available() else (lambda: None)
    for _ in range(isinma): fn()
    t = []
    for _ in range(tekrar):
        s(); a = time.perf_counter(); fn(); s()
        t.append((time.perf_counter() - a) * 1000)
    return float(np.median(t)), float(np.percentile(t, 95))


# ---- grafik stili (renk körlüğüne göre doğrulanmış sabit sıra) ----
RENK = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GRI, METIN, IKINCIL = "#c2c2c2", "#191919", "#666666"


def stil():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"], "font.size": 9,
        "axes.titlesize": 10, "axes.titleweight": "semibold", "axes.titlelocation": "left",
        "axes.labelcolor": IKINCIL, "axes.edgecolor": GRI, "xtick.color": IKINCIL, "ytick.color": IKINCIL,
        "text.color": METIN, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#e7e7e7", "grid.linewidth": .6, "axes.axisbelow": True,
        "lines.linewidth": 1.8, "legend.frameon": False, "legend.fontsize": 8, "figure.dpi": 100,
        "savefig.dpi": 170, "savefig.bbox": "tight", "figure.constrained_layout.use": True,
        "axes.prop_cycle": matplotlib.cycler(color=RENK), "image.cmap": "Blues"})
    return plt


def kaydet(fig, ad):
    import matplotlib.pyplot as plt
    fig.savefig(SEKIL / ad)
    plt.close(fig)


def isi_tablosu(ax, m, satir, sutun, fmt="{:.2f}", cmap="Blues", vmin=None, vmax=None):
    m = np.asarray(m, float)
    im = ax.imshow(m, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(sutun)), sutun, rotation=40, ha="right"); ax.set_yticks(range(len(satir)), satir)
    ax.grid(False)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            if np.isfinite(m[i, j]):
                r, g, b, _ = im.cmap(im.norm(m[i, j]))
                ax.text(j, i, fmt.format(m[i, j]), ha="center", va="center", fontsize=7,
                        color="white" if .299 * r + .587 * g + .114 * b < .55 else METIN)
    return im
