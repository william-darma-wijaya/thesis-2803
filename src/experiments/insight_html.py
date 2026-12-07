"""
Halaman HTML hasil eksperimen untuk bimbingan, dibangun dari notebook insight_and_analysis.ipynb.

Isi halaman = isi notebook apa adanya: teks markdown (cara membaca, pertanyaan, insight, jawaban),
tabel (output DataFrame), dan grafik (output PNG). Kode tidak ditampilkan. Tidak ada angka yang
dihitung atau ditulis ulang di sini, jadi angka di halaman selalu sama dengan output notebook
saat terakhir dijalankan. Setelah rerun: jalankan ulang notebook, isi insight-nya, lalu
jalankan script ini lagi.

Struktur notebook yang dibaca: Bagian A (persiapan data, sebagian jadi lampiran), Bagian B
("Cara membaca" lalu D1-D7, tiap dimensi punya subbagian ###), dan Bagian C (C1, C2, ...,
analisis tambahan). Satu sel markdown boleh berisi beberapa heading.

    python src/experiments/insight_html.py
    python src/experiments/insight_html.py --banner "Angka dari run lama."

Kode custom skripsi (bukan dari SPIDER). Butuh markdown-it-py (ikut terpasang bersama Jupyter).
"""

import argparse
import html
import json
import re
from datetime import date
from pathlib import Path

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebooks" / "analysis" / "insight_and_analysis.ipynb"
OUT = ROOT / "reports" / "hasil_eksperimen.html"
METODOLOGI = "metodologi_graphrag.html"   # halaman metodologi di folder yang sama

# Bagian A notebook (persiapan data) yang ikut ditampilkan sebagai lampiran, by nomor heading.
APPENDIX = ("3", "4.2", "4.3", "5", "6", "7", "8")

MD = MarkdownIt("commonmark", {"html": True}).enable("table")
MATH = re.compile(r"\$\$(.+?)\$\$|\$(.+?)\$", re.S)
HEADING = re.compile(r"^(#{1,3})\s+(.*)$")
NUMBER = re.compile(r"^([CD]?\d+(?:\.\d+)?)\.?\s")
NUM_CELL = re.compile(r"<td>\s*([-−]?[\d.,]+%?|nan|NaN|True|False|-)\s*</td>")
PENDING = re.compile(r"<p><em>\(([^<]*setelah hasil rerun ada[^<]*)\)</em></p>")


def src(cell) -> str:
    s = cell.get("source", "")
    return "".join(s) if isinstance(s, list) else s


def md(text: str) -> str:
    """Markdown notebook -> HTML. Rumus $...$ dilindungi dulu, lalu ditampilkan lewat MathJax."""
    store = []

    def keep(m):
        tex = m.group(1) if m.group(1) is not None else m.group(2)
        store.append((tex.strip(), m.group(1) is not None or "\n" in tex))
        return f"MATHPH{len(store) - 1}X"

    out = MD.render(MATH.sub(keep, text))
    out = out.replace("<table>", '<div class="tbl-wrap md-table"><table>').replace("</table>", "</table></div>")
    for i, (tex, display) in enumerate(store):
        rep = f'<div class="math">\\[{html.escape(tex)}\\]</div>' if display else f"\\({html.escape(tex)}\\)"
        out = out.replace(f"<p>MATHPH{i}X</p>", rep).replace(f"MATHPH{i}X", rep)
    return PENDING.sub(r'<p class="pending">\1</p>', out)


def render_output(o: dict) -> str:
    if o.get("output_type") == "stream":
        text = "".join(o.get("text", "")).strip()
        if not text:
            return ""
        return f'<div class="cap">{html.escape(text)}</div>' if "\n" not in text else f'<pre class="plain">{html.escape(text)}</pre>'
    data = o.get("data", {})
    if "image/png" in data:
        png = "".join(data["image/png"]).strip()
        return f'<figure class="plot"><img alt="Grafik dari notebook" src="data:image/png;base64,{png}"></figure>'
    if "text/html" in data:
        h = "".join(data["text/html"])
        h = re.sub(r"<style.*?</style>", "", h, flags=re.S).replace(' border="1"', "")
        h = NUM_CELL.sub(r'<td class="num">\1</td>', h)
        return f'<div class="tbl-wrap df">{h}</div>'
    if "text/plain" in data:
        return f'<pre class="plain">{html.escape("".join(data["text/plain"]))}</pre>'
    return ""


def chunks(text: str) -> list[tuple[int, str, str]]:
    """Pecah satu sel markdown di tiap baris heading: [(level, judul, isi)]. Level 0 = teks sebelum heading pertama."""
    out, level, title, buf, fence = [], 0, "", [], False
    for ln in text.strip().splitlines():
        if ln.strip().startswith("```"):
            fence = not fence
        m = None if fence else HEADING.match(ln.strip())
        if m:
            out.append((level, title, "\n".join(buf).strip()))
            level, title, buf = len(m.group(1)), m.group(2).strip(), []
        elif ln.strip() != "---":
            buf.append(ln)
    out.append((level, title, "\n".join(buf).strip()))
    return [c for c in out if c[0] or c[2]]


def parse(nb: dict) -> tuple[list[dict], dict]:
    """Potong notebook jadi blok per heading (## atau ###). Tiap blok: level, judul, bagian (A/B/C), isi.
    Juga mengembalikan teks pembuka tiap bagian (teks di bawah heading '# Bagian ...')."""
    blocks, part, intro = [], "A", {}
    for cell in nb["cells"]:
        if cell["cell_type"] == "markdown":
            for level, title, text in chunks(src(cell)):
                if level == 1:
                    for p in "ABC":
                        if f"Bagian {p}" in title:
                            part = p
                    if text:
                        intro[part] = text
                elif level:
                    blocks.append({"level": level, "title": title, "part": part, "md": text,
                                   "body": [("md", text)] if text else [], "code": 0, "outs": 0})
                elif blocks and text:
                    blocks[-1]["body"].append(("md", text))
        elif blocks:
            blocks[-1]["code"] += 1
            for o in cell.get("outputs", []):
                h = render_output(o)
                if h:
                    blocks[-1]["body"].append(("out", h))
                    blocks[-1]["outs"] += 1
    return blocks, intro


def number(title: str) -> str:
    m = NUMBER.match(title)
    return m.group(1) if m else ""


def slug(title: str) -> str:
    n = number(title)
    return ("x-" + n).lower().replace(".", "-") if n else re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


def body_html(block: dict) -> str:
    parts = []
    answer = "jawaban" in block["title"].lower()
    for kind, value in block["body"]:
        if kind == "out":
            parts.append(value)
            continue
        h = md(value)
        if value.lstrip().startswith("**Insight"):
            h = f'<div class="insight">{h}</div>'
        parts.append(h)
    if block["code"] and not block["outs"]:
        parts.append('<p class="pending">Tabel/grafik belum ada: sel kode bagian ini belum dijalankan dengan data hasil.</p>')
    inner = "\n".join(parts)
    return f'<div class="answer">{inner}</div>' if answer else inner


def short_title(title: str) -> str:
    """'D2. Efisiensi token dan performa (RM-1)' -> 'D2 · Efisiensi token dan performa'."""
    n = number(title)
    rest = NUMBER.sub("", title)
    rest = re.sub(r"\s*\(.*?\)\s*$", "", rest)
    return f"{n} · {rest}" if n else rest


def answer_card(dim: dict, ans: dict | None) -> str:
    title = html.escape(short_title(dim["title"]))
    link = f'<a href="#{slug(dim["title"])}">Lihat rinciannya →</a>'
    if ans is None:
        return f'<div class="card sum"><h3>{title}</h3><p class="pending">Belum ada bagian Jawaban.</p>{link}</div>'
    return f'<div class="card sum"><h3>{title}</h3>{md(ans["md"])}{link}</div>'


def build(nb: dict, banner: str | None) -> str:
    blocks, intro = parse(nb)
    dims, guide, extras, appendix, current = [], [], [], [], None
    for b in blocks:
        n = number(b["title"])
        if b["part"] == "B" and b["level"] == 2 and n.startswith("D"):
            current = {"block": b, "subs": []}
            dims.append(current)
        elif b["part"] == "B" and b["level"] == 2:   # mis. "Cara membaca Bagian B"
            guide.append(b)
        elif b["part"] == "B" and b["level"] == 3 and current:
            current["subs"].append(b)
        elif b["part"] == "C" and b["level"] == 2:   # C1, C2, ...: analisis tambahan
            extras.append(b)
        elif b["part"] == "A" and n in APPENDIX:
            appendix.append(b)

    def nav_group(href: str, label: str, subs: list[dict]) -> str:
        items = "".join(f'<li><a href="#{slug(s["title"])}">{html.escape(s["title"])}</a></li>' for s in subs)
        return (f'<li class="has-sub"><div class="row"><a href="#{href}">{html.escape(label)}</a>'
                f'<button class="tog" type="button" aria-label="Buka/tutup subbagian" aria-expanded="false">▸</button></div>'
                f'<ol class="subnav">{items}</ol></li>')

    nav = ['<li><a href="#ringkasan">Jawaban singkat</a></li>']
    nav += [f'<li><a href="#{slug(g["title"])}">{html.escape(g["title"])}</a></li>' for g in guide]
    for d in dims:
        nav.append(nav_group(slug(d["block"]["title"]), short_title(d["block"]["title"]), d["subs"]))
    if extras:
        nav.append(nav_group("analisis-tambahan", "Analisis tambahan", extras))
    if appendix:
        nav.append('<li><a href="#lampiran">Lampiran data</a></li>')

    cards = []
    for d in dims:
        ans = next((s for s in d["subs"] if "jawaban" in s["title"].lower()), None)
        cards.append(answer_card(d["block"], ans))

    sections = [f'''<section id="{slug(g["title"])}">
  <div class="eyebrow">Bagian B</div>
  <h2>{html.escape(g["title"])}</h2>
  {body_html(g)}
</section>''' for g in guide]
    for d in dims:
        b = d["block"]
        n = number(b["title"])
        subs = "\n".join(
            f'<h3 id="{slug(s["title"])}">{html.escape(s["title"])}</h3>\n{body_html(s)}' for s in d["subs"])
        toc = "".join(f'<a href="#{slug(s["title"])}">{html.escape(number(s["title"]) or s["title"])}</a>'
                      for s in d["subs"] if number(s["title"]))
        sections.append(f'''<section id="{slug(b["title"])}">
  <div class="eyebrow">Dimensi {html.escape(n[1:])}</div>
  <h2>{html.escape(NUMBER.sub("", b["title"]))}</h2>
  <div class="subtoc">{toc}</div>
  {body_html(b)}
  {subs}
</section>''')

    if extras:
        toc = "".join(f'<a href="#{slug(e["title"])}">{html.escape(number(e["title"]))}</a>' for e in extras)
        subs = "\n".join(f'<h3 id="{slug(e["title"])}">{html.escape(e["title"])}</h3>\n{body_html(e)}' for e in extras)
        sections.append(f'''<section id="analisis-tambahan">
  <div class="eyebrow">Bagian C</div>
  <h2>Analisis tambahan</h2>
  <div class="subtoc">{toc}</div>
  {md(intro.get("C", ""))}
  {subs}
</section>''')

    if appendix:
        items = "\n".join(
            f'<details class="apx"><summary>{html.escape(a["title"])}</summary>{body_html(a)}</details>' for a in appendix)
        sections.append(f'''<section id="lampiran">
  <div class="eyebrow">Lampiran</div>
  <h2>Tabel data</h2>
  <p>Tabel gabungan dari Bagian A notebook (persiapan data). Dipakai oleh dimensi-dimensi di atas. Klik judul untuk membuka.</p>
  {items}
</section>''')

    banner_html = f'<div class="callout warn"><b>Catatan.</b> {html.escape(banner)}</div>' if banner else ""
    math_js = ('<script>window.MathJax={tex:{inlineMath:[["\\\\(","\\\\)"]]}};</script>'
               '<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script>'
               if "\\[" in "".join(sections) or "\\(" in "".join(sections) else "")

    return TEMPLATE.format(
        nav="\n".join(nav), banner=banner_html, cards="\n".join(cards), sections="\n\n".join(sections),
        today=date.today().strftime("%d-%m-%Y"), metodologi=METODOLOGI, math=math_js,
        notebook=NOTEBOOK.relative_to(ROOT).as_posix())


TEMPLATE = """<!doctype html>
<html lang="id">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Hasil Eksperimen GraphRAG Text-to-SQL</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
{math}
<style>
:root{{
  --bg:#f6f5f1; --surface:#ffffff; --surface-2:#f0efea; --ink:#17181c; --ink-2:#3a3d46; --muted:#646a78;
  --line:#e2e0d8; --line-2:#d1cfc6; --accent:#3651c9; --accent-soft:#e7ebfb;
  --dail:#b26a00; --dail-soft:#fbefdc; --one:#2563c9; --two:#0b8a66; --two-soft:#dcf3ea;
  --shadow:0 1px 2px rgba(20,20,30,.05),0 6px 24px rgba(20,20,30,.06); --radius:14px;
}}
@media (prefers-color-scheme: dark){{
  :root:not([data-theme="light"]){{
    --bg:#121317; --surface:#1a1c22; --surface-2:#22252d; --ink:#ececea; --ink-2:#c9cad0; --muted:#9a9fac;
    --line:#2c2f38; --line-2:#3a3e49; --accent:#8ea2ff; --accent-soft:#232a4a;
    --dail:#f0a948; --dail-soft:#3a2b14; --one:#79a8ff; --two:#4cd3a3; --two-soft:#163429;
    --shadow:0 1px 2px rgba(0,0,0,.3),0 6px 24px rgba(0,0,0,.25);
  }}
}}
:root[data-theme="dark"]{{
  --bg:#121317; --surface:#1a1c22; --surface-2:#22252d; --ink:#ececea; --ink-2:#c9cad0; --muted:#9a9fac;
  --line:#2c2f38; --line-2:#3a3e49; --accent:#8ea2ff; --accent-soft:#232a4a;
  --dail:#f0a948; --dail-soft:#3a2b14; --one:#79a8ff; --two:#4cd3a3; --two-soft:#163429;
  --shadow:0 1px 2px rgba(0,0,0,.3),0 6px 24px rgba(0,0,0,.25);
}}
*{{box-sizing:border-box}}
html{{scroll-padding-top:24px}}
body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.65 Inter,system-ui,-apple-system,"Segoe UI",sans-serif;-webkit-font-smoothing:antialiased}}
code,pre{{font-family:"JetBrains Mono",ui-monospace,Consolas,monospace}}
code{{font-size:.88em;background:var(--surface-2);border:1px solid var(--line);border-radius:6px;padding:1px 5px}}
a{{color:var(--accent)}}
#progress{{position:fixed;top:0;left:0;height:3px;background:var(--accent);width:0;z-index:50}}
.layout{{display:grid;grid-template-columns:260px minmax(0,1fr);max-width:1360px;margin:0 auto}}
nav.side{{position:sticky;top:0;height:100vh;overflow:auto;padding:28px 18px 28px 24px;border-right:1px solid var(--line)}}
nav.side .brand{{font-weight:800;font-size:15px;margin-bottom:2px}}
nav.side .sub{{font-size:12px;color:var(--muted);margin-bottom:20px}}
nav.side ol{{list-style:none;margin:0;padding:0}}
nav.side li a{{display:block;padding:6px 10px;border-radius:8px;color:var(--ink-2);text-decoration:none;font-size:14px}}
nav.side li a:hover{{background:var(--surface-2)}}
nav.side li a.active{{background:var(--accent-soft);color:var(--accent);font-weight:600}}
nav.side .row{{display:flex;align-items:center;gap:2px}}
nav.side .row a{{flex:1;min-width:0}}
nav.side .tog{{flex:none;width:26px;height:26px;border:0;border-radius:6px;background:none;color:var(--ink-2);cursor:pointer;font-size:15px;transition:transform .15s}}
nav.side .tog:hover{{background:var(--surface-2);color:var(--ink)}}
nav.side li.open>.row .tog{{transform:rotate(90deg)}}
nav.side ol.subnav{{display:none;margin:2px 0 6px 12px;padding-left:8px;border-left:1px solid var(--line-2)}}
nav.side li.open>ol.subnav{{display:block}}
nav.side ol.subnav a{{font-size:13px;padding:4px 8px;color:var(--muted)}}
nav.side ol.subnav a.active{{background:none;color:var(--accent);font-weight:600}}
nav.side .other{{display:block;margin-top:18px;font-size:13px}}
.theme-btn{{margin-top:14px;border:1px solid var(--line-2);background:var(--surface);color:var(--ink-2);border-radius:8px;padding:7px 10px;font:500 13px Inter,sans-serif;cursor:pointer;width:100%}}
main{{padding:0 40px 80px;min-width:0}}
section{{padding:56px 0 12px;border-bottom:1px solid var(--line)}}
section:last-of-type{{border-bottom:0}}
.eyebrow{{font:600 12px "JetBrains Mono",monospace;letter-spacing:.08em;text-transform:uppercase;color:var(--accent);margin-bottom:8px}}
h1{{font-size:clamp(32px,4.4vw,50px);line-height:1.08;letter-spacing:-.03em;margin:0 0 18px;font-weight:800}}
h2{{font-size:clamp(24px,2.6vw,32px);line-height:1.2;letter-spacing:-.02em;margin:0 0 14px;font-weight:750}}
h3{{font-size:19px;letter-spacing:-.01em;margin:36px 0 10px;font-weight:700;scroll-margin-top:20px}}
p,li{{color:var(--ink-2)}}
p{{margin:0 0 12px;max-width:80ch}}
ul,ol{{max-width:80ch}}
.lead{{font-size:18px;max-width:74ch}}
blockquote{{margin:12px 0;padding:10px 16px;border-left:3px solid var(--line-2);background:var(--surface);border-radius:0 10px 10px 0}}
blockquote p{{margin:0;font-weight:600;color:var(--ink)}}
.hero{{padding-top:64px}}
.tags{{display:flex;flex-wrap:wrap;gap:8px;margin:14px 0 18px}}
.tag{{display:inline-flex;align-items:center;gap:6px;border:1px solid var(--line-2);background:var(--surface);border-radius:999px;padding:5px 12px;font-size:13px;color:var(--ink-2)}}
.dot{{width:9px;height:9px;border-radius:50%;display:inline-block}}
.meta{{font-size:13px;color:var(--muted)}}
.card{{background:var(--surface);border:1px solid var(--line);border-radius:var(--radius);padding:20px 22px;box-shadow:var(--shadow)}}
.sums{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;margin-top:18px}}
.sum h3{{margin:0 0 8px;font-size:17px}}
.sum p,.sum li{{font-size:14.5px}}
.sum blockquote{{background:var(--surface-2)}}
.callout{{border-left:3px solid var(--accent);background:var(--accent-soft);padding:12px 16px;border-radius:0 10px 10px 0;margin:16px 0;color:var(--ink-2);font-size:15px}}
.callout.warn{{border-color:var(--dail);background:var(--dail-soft)}}
.callout b{{color:var(--ink)}}
.insight{{border-left:3px solid var(--two);background:var(--two-soft);padding:12px 18px 2px;border-radius:0 10px 10px 0;margin:16px 0}}
.answer{{border:1.5px solid var(--accent);background:var(--surface);border-radius:var(--radius);padding:18px 22px 6px;box-shadow:var(--shadow)}}
.pending{{display:inline-block;font-size:13.5px;color:var(--muted);border:1px dashed var(--line-2);border-radius:8px;padding:6px 10px;background:var(--surface)}}
.subtoc{{display:flex;flex-wrap:wrap;gap:6px;margin:0 0 14px}}
.subtoc a{{font:500 12px "JetBrains Mono",monospace;text-decoration:none;border:1px solid var(--line-2);border-radius:999px;padding:3px 10px;color:var(--ink-2);background:var(--surface)}}
.subtoc a:hover{{border-color:var(--accent);color:var(--accent)}}
.cap{{font:600 13px "JetBrains Mono",monospace;color:var(--muted);margin:18px 0 -6px}}
pre.plain{{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:10px 14px;font-size:13px;overflow:auto}}
.tbl-wrap{{overflow-x:auto;margin:14px 0;border:1px solid var(--line);border-radius:12px;background:var(--surface)}}
table{{border-collapse:collapse;width:100%;font-size:13.5px}}
th,td{{text-align:left;padding:8px 12px;border-bottom:1px solid var(--line);vertical-align:top;white-space:nowrap}}
thead th{{font-size:12px;color:var(--muted);background:var(--surface-2);font-weight:600}}
tbody th{{color:var(--ink);font-weight:600;background:var(--surface)}}
tr:last-child td,tr:last-child th{{border-bottom:0}}
td.num{{text-align:right;font-variant-numeric:tabular-nums}}
tbody tr:hover td,tbody tr:hover th{{background:var(--surface-2)}}
.md-table th,.md-table td{{white-space:normal}}
code{{overflow-wrap:anywhere}}
figure.plot{{margin:14px 0}}
figure.plot img{{max-width:100%;height:auto;background:#fff;border-radius:12px;border:1px solid var(--line)}}
.math{{overflow-x:auto;margin:10px 0;padding:8px 12px;background:var(--surface);border:1px solid var(--line);border-radius:10px}}
details.apx{{border:1px solid var(--line);border-radius:12px;background:var(--surface);padding:10px 16px;margin:10px 0}}
details.apx summary{{cursor:pointer;font-weight:650}}
footer{{padding:36px 0 0;color:var(--muted);font-size:13px}}
@media (max-width:1020px){{
  .layout{{grid-template-columns:1fr}}
  nav.side{{position:sticky;top:0;height:auto;z-index:40;background:var(--bg);border-right:0;border-bottom:1px solid var(--line);padding:10px 16px;display:flex;align-items:center;gap:12px}}
  nav.side .brand,nav.side .sub,nav.side .other{{display:none}}
  nav.side ol{{display:flex;gap:4px;overflow-x:auto;flex:1;scrollbar-width:none}}
  nav.side li a{{white-space:nowrap;padding:6px 10px;font-size:13px}}
  nav.side .tog,nav.side ol.subnav,nav.side li.open>ol.subnav{{display:none}}
  .theme-btn{{margin:0;width:auto;flex:none}}
  main{{padding:0 16px 60px}}
  .sums{{grid-template-columns:1fr}}
}}
</style>
</head>
<body>
<div id="progress"></div>
<div class="layout">
<nav class="side" aria-label="Daftar isi">
  <div class="brand">Hasil eksperimen</div>
  <div class="sub">GraphRAG Text-to-SQL</div>
  <ol>
{nav}
  </ol>
  <a class="other" href="{metodologi}">← Halaman metodologi</a>
  <button class="theme-btn" id="themeBtn" type="button">Ganti tema</button>
</nav>
<main>
<section class="hero" id="ringkasan">
  <div class="eyebrow">Skripsi · Text-to-SQL · Spider</div>
  <h1>Hasil Eksperimen GraphRAG Text-to-SQL</h1>
  <p class="lead">Halaman ini merangkum hasil eksperimen yang membandingkan GraphRAG 1-Stage dan GraphRAG 2-Stage dengan DAIL-SQL: tabel, grafik, insight, dan jawaban untuk setiap dimensi analisis. Cara kerja metode dan arti tiap metrik ada di <a href="{metodologi}">halaman metodologi</a>.</p>
  <div class="tags">
    <span class="tag"><span class="dot" style="background:var(--dail)"></span>DAIL-SQL · baseline</span>
    <span class="tag"><span class="dot" style="background:var(--one)"></span>1-stage · GraphRAG pilih tabel</span>
    <span class="tag"><span class="dot" style="background:var(--two)"></span>2-stage · GraphRAG pilih kolom</span>
  </div>
  {banner}
  <div class="callout"><b>Penomoran dimensi.</b> Halaman ini memakai penomoran notebook: <b>D1</b> = ablation few-shot (dibahas pertama karena menentukan konfigurasi k), <b>D2–D6</b> = Dimensi 1–5 proposal (efisiensi, struktur SQL, komponen SQL, robustness, bottleneck), dan <b>D7</b> = latensi (tambahan). Di halaman metodologi, ablation few-shot adalah Dimensi 6.</div>
  <p class="meta">Dibuat otomatis dari <code>{notebook}</code> pada {today}. Semua angka, tabel, dan grafik adalah output notebook saat terakhir dijalankan; tidak ada yang dihitung ulang.</p>
  <h2 style="margin-top:34px">Jawaban singkat per dimensi</h2>
  <div class="sums">
{cards}
  </div>
</section>

{sections}

<footer>Dibangun oleh <code>src/experiments/insight_html.py</code> dari <code>{notebook}</code>.</footer>
</main>
</div>
<script>
const $$=(s)=>[...document.querySelectorAll(s)];
const root=document.documentElement;
try{{const t=localStorage.getItem("he-theme");if(t)root.setAttribute("data-theme",t);}}catch(e){{}}
document.getElementById("themeBtn").addEventListener("click",()=>{{
  const dark=root.getAttribute("data-theme")==="dark"||(!root.getAttribute("data-theme")&&matchMedia("(prefers-color-scheme: dark)").matches);
  const next=dark?"light":"dark";root.setAttribute("data-theme",next);try{{localStorage.setItem("he-theme",next);}}catch(e){{}}
}});
/* Gulir lewat JS supaya tautan tetap jalan walau file dibuka langsung dari disk. */
document.addEventListener("click",e=>{{
  const a=e.target.closest('a[href^="#"]');if(!a)return;
  const el=document.getElementById(a.getAttribute("href").slice(1));if(!el)return;
  e.preventDefault();el.scrollIntoView({{block:"start"}});try{{history.pushState(null,"",a.getAttribute("href"));}}catch(err){{}}
}});
/* Menu samping: tiap dimensi bisa dibuka (tombol ▸) untuk memilih subbagian.
   Dimensi yang sedang dibaca terbuka otomatis; yang dibuka manual tetap terbuka. */
const items=$$("nav.side > ol > li"),links=items.map(li=>li.querySelector("a")),
      secs=links.map(a=>document.getElementById(a.getAttribute("href").slice(1)));
function setOpen(li,on){{li.classList.toggle("open",on);const b=li.querySelector(".tog");if(b)b.setAttribute("aria-expanded",on);}}
$$("nav.side .tog").forEach(b=>b.addEventListener("click",()=>{{const li=b.closest("li");li.dataset.manual=1;setOpen(li,!li.classList.contains("open"));}}));
let lastIdx=-1;
function onScroll(){{
  const h=root;document.getElementById("progress").style.width=(h.scrollTop/(h.scrollHeight-h.clientHeight||1)*100)+"%";
  let idx=0;secs.forEach((s,i)=>{{if(s&&s.getBoundingClientRect().top<140)idx=i;}});
  links.forEach((a,i)=>a.classList.toggle("active",i===idx));
  if(idx!==lastIdx){{
    items.forEach((li,i)=>{{if(li.classList.contains("has-sub")&&!li.dataset.manual)setOpen(li,i===idx);}});
    lastIdx=idx;
  }}
  const sub=[...items[idx].querySelectorAll(".subnav a")];let si=-1;
  sub.forEach((a,i)=>{{const el=document.getElementById(a.getAttribute("href").slice(1));if(el&&el.getBoundingClientRect().top<140)si=i;}});
  $$("nav.side .subnav a").forEach(a=>a.classList.remove("active"));if(si>=0)sub[si].classList.add("active");
  /* jaga item aktif tetap terlihat di menu samping (tanpa ikut menggulir halaman) */
  const nav=document.querySelector("nav.side"),cur=si>=0?sub[si]:links[idx];
  if(nav.scrollHeight>nav.clientHeight&&cur){{
    const nr=nav.getBoundingClientRect(),cr=cur.getBoundingClientRect();
    if(cr.top<nr.top+60||cr.bottom>nr.bottom-60)nav.scrollTop+=cr.top-nr.top-nr.height/3;
  }}
}}
addEventListener("scroll",onScroll,{{passive:true}});onScroll();
</script>
</body>
</html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description="Bangun reports/hasil_eksperimen.html dari insight_and_analysis.ipynb.")
    ap.add_argument("--notebook", type=Path, default=NOTEBOOK)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--banner", default=None, help="catatan kuning di atas halaman, mis. 'Angka dari run lama.'")
    args = ap.parse_args()

    nb = json.loads(args.notebook.read_text(encoding="utf-8"))
    page = build(nb, args.banner)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(page, encoding="utf-8")
    print(f"Ditulis: {args.out} ({len(page) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
