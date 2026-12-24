"""HTML -> PDF rapor yardımcıları. Tablolardaki ve metindeki bütün sayılar results/ dosyalarından okunur."""
import html, os, shutil, subprocess, tempfile
from pathlib import Path
import pandas as pd
from ortak import KOK, SEKIL

CSS = """
@page{size:A4;margin:18mm 17mm 18mm 17mm;@bottom-center{content:counter(page) " / " counter(pages);font:8pt 'Segoe UI';color:#666}}
*{box-sizing:border-box}body{font:9.6pt/1.45 'Segoe UI',Arial,sans-serif;color:#191919;margin:0}
h1{font-size:19pt;line-height:1.2;margin:0 0 6pt}h2{font-size:13pt;margin:15pt 0 5pt;border-bottom:1px solid #c2c2c2;padding-bottom:2pt;break-after:avoid}h3{font-size:10.6pt;margin:10pt 0 3pt;break-after:avoid}
p{margin:0 0 6pt;text-align:left}ul,ol{margin:0 0 6pt;padding-left:16pt}li{margin-bottom:2pt}
table{border-collapse:collapse;width:100%;font-size:8pt;margin:3pt 0 9pt;font-variant-numeric:tabular-nums}th{text-align:left;border-bottom:1.2px solid #191919;padding:2.5pt 4pt;font-weight:600;vertical-align:bottom}td{border-bottom:.5px solid #e0e0e0;padding:2.3pt 4pt;vertical-align:top}tr{break-inside:avoid}thead{display:table-header-group}
td.s,th.s{text-align:right}.cap{font-size:8.3pt;color:#444;margin:7pt 0 1pt;break-after:avoid;break-inside:avoid}.dar table{font-size:7.3pt}.dar td{white-space:nowrap}.dar td,.dar th{padding-left:2.5pt;padding-right:2.5pt}figure{margin:6pt 0 9pt;break-inside:avoid}figure img{width:100%;display:block}figcaption{font-size:8.3pt;color:#444;margin-top:2pt}
.kapak{margin-bottom:12pt;border-bottom:2px solid #191919;padding-bottom:8pt}.kapak p{margin:1pt 0;color:#444}.not{border-left:3px solid #f2a600;padding:4pt 8pt;background:#fdf7e8;margin:6pt 0 9pt;break-inside:avoid}code{font:8.4pt Consolas,monospace}.ref{font-size:8.6pt}
"""


def tr(v, n=3, isaret=False):
    """Türkçe ondalık biçim."""
    if v is None or (isinstance(v, float) and v != v): return "–"
    return f"{v:{'+' if isaret else ''}.{n}f}".replace(".", ",").replace("-", "−")


def os_(o, n=3): return tr(o["ortalama"], n) + (f" ± {tr(o['std'], n)}" if o.get("std") is not None else "")


def tablo(satirlar, baslik, aciklama=None, sol=1):
    h = f"<p class=cap>{aciklama}</p>" if aciklama else ""; c = lambda j: "" if j < sol else " class=s"
    h += "<table><thead><tr>" + "".join(f"<th{c(j)}>{b}</th>" for j, b in enumerate(baslik)) + "</tr></thead><tbody>"
    return h + "".join("<tr>" + "".join(f"<td{c(j)}>{v}</td>" for j, v in enumerate(s)) + "</tr>" for s in satirlar) + "</tbody></table>"


def sekil(ad, aciklama, gen=100):
    p = SEKIL / ad; assert p.exists(), p
    return f"<figure><img src='{p.as_uri()}' style='width:{gen}%'><figcaption>{aciklama}</figcaption></figure>"


KATKI = """<h2>Kaynak, dış kod ve katkı beyanı</h2>
<p><b>Veri, model ve dış kod.</b> Veri seti UCI Bike Sharing arşivinden alındı. Hazır modeller ve ağırlıkları <code>tabpfn</code> (TabPFN v2), <code>tabicl</code> (TabICL v2) ve <code>chronos-forecasting</code> (Chronos-2) paketlerinden; klasik modeller scikit-learn'den; SHAP değerleri <code>shap</code> paketinden geldi. Zaman takvimi kuralı dersin yardımcı defterinden (<code>Veri_Sizintisi_Kontrol.ipynb</code>) uyarlandı.</p>
<p><b>Yapay zekâ araçları.</b> Claude (Anthropic) deney kodunun yazılmasında, deneylerin çalıştırılmasında, şekillerin üretilmesinde ve rapor metninin hazırlanmasında kullanıldı. Antigravity, proje planlama ve yönlendirme ile çalışmanın ödev yönergesine göre denetiminde kullanıldı.</p>
<p><b>Öğrenci.</b> Projenin yürütülmesi, araçların yönlendirilmesi, düzeltme kararları ve teslim JustLotus'a aittir.</p>"""


def pdf(govde, baslik, alt):
    kap = f"<div class=kapak><h1>{baslik}</h1><p>{alt}</p><p><b>JustLotus</b> · Yapay Sinir Ağları final projesi, 2026–2027</p></div>"
    (KOK / "Rapor.html").write_text(f"<!doctype html><html lang=tr><meta charset=utf-8><title>{html.escape(baslik)}</title><style>{CSS}</style><body>{kap}{govde}</body></html>", encoding="utf-8")
    ad = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", r"C:\Program Files\Google\Chrome\Application\chrome.exe", shutil.which("chromium"), shutil.which("google-chrome")]
    t = next((a for a in ad if a and Path(a).exists()), None)
    if not t: return print("Edge/Chrome yok: Rapor.html tarayıcıdan PDF olarak yazdırılabilir")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        subprocess.run([t, "--headless=new", "--disable-gpu", f"--user-data-dir={d}", "--no-pdf-header-footer", f"--print-to-pdf={KOK / 'Rapor.pdf'}", (KOK / "Rapor.html").as_uri()], check=True, capture_output=True, timeout=180)
    (KOK / "Rapor.html").unlink(); print("Rapor.pdf yazıldı")
