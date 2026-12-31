#!/usr/bin/env python3
"""
collect_rus_serifs_v5.py — параллельная версия v4.

Что нового:
  * ProcessPoolExecutor — параллельное сканирование семейств / файлов
  * Каждый воркер работает в своём TEMP-подкаталоге (pid)
  * Подавление шума fontTools через logging
  * Прогресс-репорты
  * Устойчиво к падению одного воркера (try/except на future)
"""

import os
import csv
import logging
import warnings
import shutil
import random
import hashlib
from pathlib import Path
from collections import Counter

from concurrent.futures import ProcessPoolExecutor, as_completed

from fontTools.ttLib import TTFont, TTCollection
from fontTools.pens.recordingPen import RecordingPen
from fontTools.varLib.instancer import instantiateVariableFont

# ---- подавляем шум fontTools ----
logging.getLogger("fontTools").setLevel(logging.ERROR)
logging.getLogger("fontTools.ttLib").setLevel(logging.ERROR)
logging.getLogger("fontTools.varLib").setLevel(logging.ERROR)
warnings.filterwarnings("ignore")

# ----------------------------- НАСТРОЙКИ -----------------------------

GFONTS_DIR   = Path(r"E:\gfonts\fonts")
WIN_FONTS_DIR = Path(r"C:\Windows\Fonts")
TEMP_ROOT    = Path(r"E:\deepvecfont_v2_cli\temp_extracted_v5")
OUTPUT_DIR   = Path(r"E:\deepvecfont_v2_cli\deepvecfont-v2\data\font_ttfs\rus")
MANIFEST_CSV = OUTPUT_DIR / "manifest.csv"

LICENSE_DIRS = ["ofl", "apache", "ufl"]

CHARSET = "АБВГДЕЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯабвгдежзийклмнопрстуфхцчшщъыьэюя"
REQUIRED_CODEPOINTS = [ord(c) for c in CHARSET]

MAX_CONTOUR_CMDS        = 180
MAX_WEIGHTS_PER_FAMILY  = 12
INCLUDE_ITALIC          = True
INCLUDE_WINDOWS_FONTS   = True
TARGET_WEIGHTS          = [250, 300, 400, 500, 600, 700, 800]

INCLUDE_SERIF   = True
INCLUDE_SANS    = True
INCLUDE_UNKNOWN = True

SPLIT_BY_STYLE  = True
TRAIN_RATIO     = 0.94
RANDOM_SEED     = 42
CLEAR_OUTPUT_BEFORE_COPY = True
DRY_RUN         = False

# Число воркеров. 0 → auto (cpu_count - 1, max 8).
# На 8-ядерном CPU 8 воркеров ≈ 400–600 МБ RSS суммарно.
WORKERS         = 0
PROGRESS_EVERY  = 50   # печатать прогресс каждые N семейств/файлов

SERIF_KEYWORDS = [
    "serif", "times", "georgia", "garamond", "baskerville", "bodoni",
    "palatino", "cambria", "constantia", "book", "antiqua", "century",
    "charter", "caslon", "didot", "merriweather", "playfair", "lora",
    "ptserif", "pt_serif", "noto_serif", "notoserif", "libre", "crimson",
    "ebgaramond", "cormorant", "literata", "spectral", "vollkorn", "bitter",
    "sylfaen", "calisto", "goudy", "perpetua", "rockwell", "clarendon",
    "slab", "arvo", "zilla", "rokkitt", "podkova", "tinos", "yeseva",
    "prata", "alice", "forum", "marcellus", "cinzel", "amiri", "cardo",
    "domine", "fauna", "glegoo", "halant", "judson", "kameron", "kreon",
    "lusitana", "lustria", "mate", "neuton", "oldstandard", "ovos",
    "poly", "quando", "quattrocento", "radley", "rufina", "sanchez",
    "slabo", "sorts", "stix", "tienne", "trirong", "ultra", "unna", "vidaloka",
]

SANS_KEYWORDS = [
    "sans", "grotesk", "grotesque", "gothic", "arial", "helvetica",
    "roboto_flex", "mono", "code",
]

# ----------------------------- УТИЛИТЫ -----------------------------

def sanitize(name: str) -> str:
    for ch in "[] ,()":
        name = name.replace(ch, "_")
    while "__" in name:
        name = name.replace("__", "_")
    return name.strip("_")


def unique_name(name: str, used: set, max_len: int = 100) -> str:
    if "." in name:
        base, ext = name.rsplit(".", 1)
        ext = "." + ext
    else:
        base, ext = name, ""
    base = base[:max_len]
    candidate = base + ext
    i = 1
    while candidate.lower() in used:
        candidate = f"{base}_{i}{ext}"
        i += 1
    used.add(candidate.lower())
    return candidate


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _worker_temp_dir() -> Path:
    """Свой TEMP-подкаталог на каждый процесс."""
    d = TEMP_ROOT / f"pid_{os.getpid()}"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ----------------------------- МЕТАДАННЫЕ -----------------------------

def metadata_category(family_dir: Path) -> str | None:
    meta = family_dir / "METADATA.pb"
    if not meta.exists():
        return None
    try:
        content = meta.read_text(encoding="utf-8", errors="ignore")
        for cat in ("SERIF", "SANS_SERIF", "DISPLAY", "HANDWRITING", "MONOSPACE"):
            if f'category: "{cat}"' in content:
                return cat
    except Exception:
        pass
    return None


def font_family_name(font: TTFont) -> str:
    if "name" not in font:
        return ""
    for rec in font["name"].names:
        if rec.nameID == 1:
            try:
                return rec.toUnicode()
            except Exception:
                pass
    return ""


def font_weight(font: TTFont) -> int | None:
    if "OS/2" in font:
        try:
            w = font["OS/2"].usWeightClass
            if 1 <= w <= 1000:
                return w
        except Exception:
            pass
    return None


def font_is_italic(font: TTFont, name_lower: str) -> bool:
    if "OS/2" in font:
        try:
            if font["OS/2"].fsSelection & 0x01:
                return True
        except Exception:
            pass
    if "head" in font:
        try:
            if font["head"].macStyle & 0x02:
                return True
        except Exception:
            pass
    return "italic" in name_lower or "oblique" in name_lower


def classify_style(font: TTFont, name_lower: str, category: str | None) -> str:
    if category == "SERIF":
        return "serif"
    if category == "SANS_SERIF":
        return "sans"

    try:
        if "OS/2" in font and hasattr(font["OS/2"], "panose"):
            s = font["OS/2"].panose.bSerifStyle
            if 2 <= s <= 10:
                return "serif"
            if 11 <= s <= 15:
                return "sans"
    except Exception:
        pass

    if "serif" in name_lower:
        return "serif"
    if any(k in name_lower for k in SANS_KEYWORDS):
        return "sans"
    if any(k in name_lower for k in SERIF_KEYWORDS):
        return "serif"
    return "unknown"


# ----------------------------- ПРОВЕРКА (воркер-локальная) -----------------------------

def probe_font(ttf_path: Path, category: str | None):
    """
    Возвращает (meta_or_None, reject_reason_or_None).
    meta = {path, style, weight, italic, family, md5}
    """
    name_lower = ttf_path.stem.lower()
    try:
        with TTFont(ttf_path, lazy=True) as font:
            style = classify_style(font, name_lower, category)

            if style == "sans" and not INCLUDE_SANS:
                return None, "style_excluded"
            if style == "serif" and not INCLUDE_SERIF:
                return None, "style_excluded"
            if style == "unknown" and not INCLUDE_UNKNOWN:
                return None, "style_excluded"

            cmap = font.getBestCmap()
            if not cmap:
                return None, "no_cmap"

            glyph_set = font.getGlyphSet()
            pen = RecordingPen()

            for cp in REQUIRED_CODEPOINTS:
                gname = cmap.get(cp)
                if not gname or gname == ".notdef" or gname not in glyph_set:
                    return None, "missing_glyph"
                pen.value.clear()
                glyph_set[gname].draw(pen)
                n = sum(1 for op, _ in pen.value
                        if op in ("moveTo", "lineTo", "curveTo", "qCurveTo"))
                if n == 0:
                    return None, "empty_glyph"
                if n > MAX_CONTOUR_CMDS:
                    return None, "too_complex"

            return {
                "path":     ttf_path,
                "style":    style,
                "weight":   font_weight(font),
                "italic":   font_is_italic(font, name_lower),
                "family":   font_family_name(font),
                "md5":      md5_file(ttf_path),
            }, None
    except Exception:
        return None, "error"


def extract_variable_instances(var_ttf: Path, category: str | None):
    """Возвращает (instances_meta, stats_dict)."""
    out = []
    stats = Counter()
    try:
        with TTFont(var_ttf) as font:
            if "fvar" not in font:
                return out, stats
            axes = {a.axisTag: (a.minValue, a.maxValue) for a in font["fvar"].axes}
            if "wght" not in axes:
                return out, stats
            min_w, max_w = axes["wght"]
            base_name = sanitize(var_ttf.stem)
            wdir = _worker_temp_dir()

            for w in TARGET_WEIGHTS:
                if not (min_w <= w <= max_w):
                    continue
                try:
                    with TTFont(var_ttf) as inst_font:
                        inst = instantiateVariableFont(
                            inst_font, {"wght": w},
                            inplace=False, updateFontNames=False,
                        )
                        out_path = wdir / f"{base_name}_w{w}.ttf"
                        inst.save(out_path)
                    meta, reason = probe_font(out_path, category)
                    if meta:
                        out.append(meta)
                    elif reason:
                        stats[reason] += 1
                except Exception:
                    stats["var_instance_error"] += 1
    except Exception:
        stats["var_open_error"] += 1
    return out, stats


def unpack_ttc(ttc_path: Path, category: str | None):
    """Распаковывает TTC с pre-check по cmap. Возвращает (metas, stats)."""
    out = []
    stats = Counter()
    try:
        ttc = TTCollection(ttc_path)
        for idx, font in enumerate(ttc.fonts):
            cmap = font.getBestCmap() or {}
            if not any(cp in cmap for cp in (0x0410, 0x0430, 0x044F)):
                stats["ttc_no_cyrillic"] += 1
                continue
            wdir = _worker_temp_dir()
            out_path = wdir / sanitize(f"{ttc_path.stem}_sub{idx}.ttf")
            try:
                font.save(out_path)
            except Exception:
                stats["ttc_save_error"] += 1
                continue
            meta, reason = probe_font(out_path, category)
            if meta:
                out.append(meta)
            elif reason:
                stats[reason] += 1
    except Exception:
        stats["ttc_open_error"] += 1
    return out, stats


# ----------------------------- ВОРКЕРЫ (top-level, picklable) -----------------------------

def worker_gf_family(family_dir: Path, category: str | None):
    """Обрабатывает одно семейство Google Fonts. Возвращает (metas, stats)."""
    stats = Counter()
    files = []
    for pat in ("*.ttf", "*.otf"):
        files.extend(family_dir.rglob(pat))
    files = [f for f in files if not f.name.startswith(".")]
    if not INCLUDE_ITALIC:
        files = [f for f in files if "italic" not in f.stem.lower()]

    static_files = [f for f in files if "[" not in f.name]
    var_files    = [f for f in files if "[" in f.name]

    picked = []

    # --- статика ---
    static_meta = []
    for f in static_files:
        meta, reason = probe_font(f, category)
        if meta:
            static_meta.append(meta)
        elif reason:
            stats[reason] += 1

    def sort_key(m):
        italic_prio = 1 if m["italic"] else 0
        w = m["weight"] or 400
        w_prio = 0 if w in (400, 700) else (1 if w in (300, 500, 600) else 2)
        return (italic_prio, w_prio, w, str(m["path"]))

    static_meta.sort(key=sort_key)
    picked.extend(static_meta[:MAX_WEIGHTS_PER_FAMILY])

    # --- вариативные ---
    for vf in sorted(var_files, key=lambda p: (0 if "italic" not in p.stem.lower() else 1, str(p))):
        if len(picked) >= MAX_WEIGHTS_PER_FAMILY:
            break
        remaining = MAX_WEIGHTS_PER_FAMILY - len(picked)
        inst_metas, inst_stats = extract_variable_instances(vf, category)
        stats.update(inst_stats)
        inst_metas.sort(key=lambda m: (1 if m["italic"] else 0, m["weight"] or 400))
        picked.extend(inst_metas[:remaining])

    return picked[:MAX_WEIGHTS_PER_FAMILY], stats


def worker_win_file(path: Path):
    """Обрабатывает один .ttf/.otf/.ttc из Windows Fonts. Возвращает (metas, stats)."""
    stats = Counter()
    if path.suffix.lower() == ".ttc":
        return unpack_ttc(path, None)
    meta, reason = probe_font(path, None)
    if meta:
        return [meta], stats
    if reason:
        stats[reason] += 1
    return [], stats


# ----------------------------- MAIN -----------------------------

def main():
    n_workers = WORKERS if WORKERS > 0 else min((os.cpu_count() or 4) - 1, 8)
    print(f"Воркеров: {n_workers} (CPU: {os.cpu_count()})")

    if TEMP_ROOT.exists():
        shutil.rmtree(TEMP_ROOT)
    TEMP_ROOT.mkdir(parents=True, exist_ok=True)

    reject_stats = Counter()
    selected: list[dict] = []

    # ---------- 1. Google Fonts ----------
    if GFONTS_DIR.exists():
        print("\n[1/2] Google Fonts...")
        gf_tasks = []  # (family_dir, category)
        for lic in LICENSE_DIRS:
            lic_dir = GFONTS_DIR / lic
            if not lic_dir.is_dir():
                continue
            for family_dir in sorted(lic_dir.iterdir()):
                if not family_dir.is_dir():
                    continue
                cat = metadata_category(family_dir)
                if cat == "SANS_SERIF" and not INCLUDE_SANS:
                    continue
                if cat in ("DISPLAY", "HANDWRITING") and not INCLUDE_UNKNOWN:
                    continue
                gf_tasks.append((family_dir, cat))

        print(f"  Семейств к обработке: {len(gf_tasks)}")
        done = 0
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futures = [ex.submit(worker_gf_family, d, c) for d, c in gf_tasks]
            for fut in as_completed(futures):
                done += 1
                try:
                    metas, stats = fut.result()
                except Exception:
                    reject_stats["worker_error"] += 1
                    continue
                reject_stats.update(stats)
                for m in metas:
                    m["source"] = "gf"
                    m["license"] = "gf"
                    selected.append(m)
                if done % PROGRESS_EVERY == 0:
                    print(f"  ...{done}/{len(gf_tasks)}  (найдено {len(selected)})")

    # ---------- 2. Windows Fonts ----------
    if INCLUDE_WINDOWS_FONTS and WIN_FONTS_DIR.exists():
        print("\n[2/2] Windows Fonts...")
        win_files = []
        for ext in ("*.ttf", "*.otf", "*.ttc"):
            win_files.extend(WIN_FONTS_DIR.rglob(ext))
        win_files = [f for f in win_files if not f.name.startswith(".")]
        if not INCLUDE_ITALIC:
            win_files = [f for f in win_files if "italic" not in f.stem.lower()]
        print(f"  Файлов: {len(win_files)}")

        done = 0
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futures = [ex.submit(worker_win_file, p) for p in win_files]
            for fut in as_completed(futures):
                done += 1
                try:
                    metas, stats = fut.result()
                except Exception:
                    reject_stats["worker_error"] += 1
                    continue
                reject_stats.update(stats)
                for m in metas:
                    m["source"] = "win"
                    m["license"] = "system"
                    selected.append(m)
                if done % PROGRESS_EVERY == 0:
                    print(f"  ...{done}/{len(win_files)}  (найдено {len(selected)})")

    # ---------- дедупликация по MD5 ----------
    unique_by_md5 = {}
    for m in selected:
        h = m["md5"]
        if h in unique_by_md5:
            reject_stats["duplicate_md5"] += 1
        else:
            unique_by_md5[h] = m
    selected = list(unique_by_md5.values())

    # ---------- отчёт ----------
    style_counts = Counter(m["style"] for m in selected)
    print(f"\n=== Итог ===")
    print(f"Уникальных файлов: {len(selected)}")
    for s, c in style_counts.items():
        print(f"  {s:8s}: {c}")
    print("\nПричины отказов:")
    for k, v in reject_stats.most_common():
        print(f"  {k:24s}: {v}")

    if not selected or DRY_RUN:
        shutil.rmtree(TEMP_ROOT, ignore_errors=True)
        return

    # ---------- train/test ----------
    random.seed(RANDOM_SEED)
    random.shuffle(selected)
    split_idx = int(len(selected) * TRAIN_RATIO)
    splits = {"train": selected[:split_idx], "test": selected[split_idx:]}

    if CLEAR_OUTPUT_BEFORE_COPY and OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    used_names: set[str] = set()
    rows = []
    for split_name, items in splits.items():
        for m in items:
            style_dir = m["style"] if SPLIT_BY_STYLE else ""
            target_dir = (OUTPUT_DIR / style_dir / split_name) if SPLIT_BY_STYLE \
                         else (OUTPUT_DIR / split_name)
            target_dir.mkdir(parents=True, exist_ok=True)
            safe = unique_name(sanitize(m["path"].name), used_names)
            dst = target_dir / safe
            shutil.copy2(m["path"], dst)
            rows.append({
                "filename": safe,
                "family":   m.get("family", ""),
                "source":   m.get("source", ""),
                "license":  m.get("license", ""),
                "style":    m["style"],
                "weight":   m.get("weight") or "",
                "italic":   int(bool(m.get("italic"))),
                "split":    split_name,
                "style_dir": style_dir if SPLIT_BY_STYLE else "",
            })

    with open(MANIFEST_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "filename", "family", "source", "license",
            "style", "weight", "italic", "split", "style_dir",
        ])
        writer.writeheader()
        writer.writerows(rows)

    shutil.rmtree(TEMP_ROOT, ignore_errors=True)

    print(f"\nСкопировано в {OUTPUT_DIR}")
    print(f"  train={len(splits['train'])}, test={len(splits['test'])}")
    print(f"  Манифест: {MANIFEST_CSV}")


if __name__ == "__main__":
    main()