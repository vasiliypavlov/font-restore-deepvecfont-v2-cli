#!/usr/bin/env python3
"""
collect_rus_fonts_v4.py — отбор кириллических шрифтов для DeepVecFont-v2.

Отличия от v3:
  * style_class = "serif" | "sans" | "unknown" (вместо bool)
  * Приоритет прямых начертаний (roman) над курсивами при отборе из семейства
  * Вес читается из OS/2.usWeightClass, а не угадывается по имени
  * Рекурсивный поиск (rglob) — подхватывает подпапки static/, variable/
  * Полный отчёт об отказах (Counter) + CSV-манифест с метаданными
  * Опциональное разделение вывода по style_class
  * TTC распаковываются только при наличии кириллицы (быстрый pre-check)
  * Уникализация имён после санитизации (избегаем коллизий)
"""

import os
import csv
import shutil
import random
import hashlib
from pathlib import Path
from collections import Counter, defaultdict

from fontTools.ttLib import TTFont, TTCollection
from fontTools.pens.recordingPen import RecordingPen
from fontTools.varLib.instancer import instantiateVariableFont

# ----------------------------- НАСТРОЙКИ -----------------------------

GFONTS_DIR = Path(r"E:\gfonts\fonts")
WIN_FONTS_DIR = Path(r"C:\Windows\Fonts")
TEMP_DIR = Path(r"E:\deepvecfont_v2_cli\temp_extracted")
OUTPUT_DIR = Path(r"E:\deepvecfont_v2_cli\deepvecfont-v2\data\font_ttfs\rus")
MANIFEST_CSV = OUTPUT_DIR / "manifest.csv"

LICENSE_DIRS = ["ofl", "apache", "ufl"]

CHARSET = "АБВГДЕЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯабвгдежзийклмнопрстуфхцчшщъыьэюя"
REQUIRED_CODEPOINTS = [ord(c) for c in CHARSET]

MAX_CONTOUR_CMDS = 180
MAX_WEIGHTS_PER_FAMILY = 12
INCLUDE_ITALIC = True
INCLUDE_WINDOWS_FONTS = True
TARGET_WEIGHTS = [250, 300, 400, 500, 600, 700, 800]

# Какие стили включать
INCLUDE_SERIF = True
INCLUDE_SANS = True
INCLUDE_UNKNOWN = True   # осторожно: сюда попадают script/display, они обычно отсеиваются фильтром сложности

# Структура вывода
SPLIT_BY_STYLE = True    # OUTPUT_DIR/{style}/{train,test}/file.ttf
                        # False → OUTPUT_DIR/{train,test}/file.ttf

TRAIN_RATIO = 0.94
RANDOM_SEED = 42
CLEAR_OUTPUT_BEFORE_COPY = True
DRY_RUN = False          # True → только подсчёт, без копирования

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
    """Возвращает уникальное имя (case-insensitive), обрезая базу до max_len."""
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


# ----------------------------- МЕТАДАННЫЕ -----------------------------

def metadata_category(family_dir: Path) -> str | None:
    """Возвращает category из METADATA.pb, если он есть."""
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
    """Возвращает 'serif' | 'sans' | 'unknown'."""
    # 1. METADATA.pb — самый надёжный источник
    if category == "SERIF":
        return "serif"
    if category == "SANS_SERIF":
        return "sans"

    # 2. PANOSE
    try:
        if "OS/2" in font and hasattr(font["OS/2"], "panose"):
            s = font["OS/2"].panose.bSerifStyle
            if 2 <= s <= 10:
                return "serif"
            if 11 <= s <= 15:
                return "sans"
    except Exception:
        pass

    # 3. Имя файла: sans-ключи проверяем первыми, но "serif" в имени сильнее
    if "serif" in name_lower:
        return "serif"
    if any(k in name_lower for k in SANS_KEYWORDS):
        return "sans"
    if any(k in name_lower for k in SERIF_KEYWORDS):
        return "serif"
    return "unknown"


# ----------------------------- ПРОВЕРКА ПРИГОДНОСТИ -----------------------------

def probe_font(ttf_path: Path, category: str | None, reject_stats: Counter) -> dict | None:
    """Открывает шрифт, проверяет пригодность. Возвращает метаданные или None."""
    name_lower = ttf_path.stem.lower()
    try:
        with TTFont(ttf_path, lazy=True) as font:
            style = classify_style(font, name_lower, category)

            # Ранний выход по стилю
            if style == "sans" and not INCLUDE_SANS:
                reject_stats["style_excluded"] += 1
                return None
            if style == "serif" and not INCLUDE_SERIF:
                reject_stats["style_excluded"] += 1
                return None
            if style == "unknown" and not INCLUDE_UNKNOWN:
                reject_stats["style_excluded"] += 1
                return None

            cmap = font.getBestCmap()
            if not cmap:
                reject_stats["no_cmap"] += 1
                return None

            glyph_set = font.getGlyphSet()
            pen = RecordingPen()

            for cp in REQUIRED_CODEPOINTS:
                gname = cmap.get(cp)
                if not gname or gname == ".notdef" or gname not in glyph_set:
                    reject_stats["missing_glyph"] += 1
                    return None
                pen.value.clear()
                glyph_set[gname].draw(pen)
                n = sum(1 for op, _ in pen.value
                        if op in ("moveTo", "lineTo", "curveTo", "qCurveTo"))
                if n == 0:
                    reject_stats["empty_glyph"] += 1
                    return None
                if n > MAX_CONTOUR_CMDS:
                    reject_stats["too_complex"] += 1
                    return None

            return {
                "path": ttf_path,
                "style": style,
                "weight": font_weight(font),
                "italic": font_is_italic(font, name_lower),
                "family": font_family_name(font),
            }
    except Exception:
        reject_stats["error"] += 1
        return None


# ----------------------------- ВАРИАТИВНЫЕ ШРИФТЫ -----------------------------

def extract_variable_instances(var_ttf: Path, category: str | None,
                               reject_stats: Counter) -> list[dict]:
    """Нарезает вариативный шрифт на TARGET_WEIGHTS инстансы и проверяет каждый."""
    instances = []
    try:
        with TTFont(var_ttf) as font:
            if "fvar" not in font:
                return []
            axes = {a.axisTag: (a.minValue, a.maxValue) for a in font["fvar"].axes}
            if "wght" not in axes:
                return []
            min_w, max_w = axes["wght"]
            base_name = sanitize(var_ttf.stem)

            for w in TARGET_WEIGHTS:
                if not (min_w <= w <= max_w):
                    continue
                try:
                    with TTFont(var_ttf) as inst_font:
                        inst = instantiateVariableFont(
                            inst_font, {"wght": w}, inplace=False, updateFontNames=False
                        )
                        out_path = TEMP_DIR / f"{base_name}_w{w}.ttf"
                        inst.save(out_path)
                    meta = probe_font(out_path, category, reject_stats)
                    if meta:
                        instances.append(meta)
                except Exception:
                    reject_stats["var_instance_error"] += 1
    except Exception:
        reject_stats["var_open_error"] += 1
    return instances


# ----------------------------- TTC -----------------------------

def unpack_ttc(ttc_path: Path, category: str | None,
               reject_stats: Counter) -> list[dict]:
    """Распаковывает TTC. Перед сохранением проверяет наличие кириллицы в cmap."""
    out = []
    try:
        ttc = TTCollection(ttc_path)
        for idx, font in enumerate(ttc.fonts):
            cmap = font.getBestCmap() or {}
            # Быстрый pre-check: есть ли хоть одна кириллическая буква
            if not any(cp in cmap for cp in (0x0410, 0x0430, 0x044F)):
                reject_stats["ttc_no_cyrillic"] += 1
                continue
            out_path = TEMP_DIR / sanitize(f"{ttc_path.stem}_sub{idx}.ttf")
            try:
                font.save(out_path)
            except Exception:
                reject_stats["ttc_save_error"] += 1
                continue
            meta = probe_font(out_path, category, reject_stats)
            if meta:
                out.append(meta)
    except Exception:
        reject_stats["ttc_open_error"] += 1
    return out


# ----------------------------- ОТБОР ИЗ СЕМЕЙСТВА -----------------------------

def pick_family(family_dir: Path, category: str | None,
                reject_stats: Counter) -> list[dict]:
    """Отбирает до MAX_WEIGHTS_PER_FAMILY начертаний из одного семейства."""
    files = []
    for pat in ("*.ttf", "*.otf"):
        files.extend(family_dir.rglob(pat))
    files = [f for f in files if not f.name.startswith(".")]
    if not INCLUDE_ITALIC:
        files = [f for f in files if "italic" not in f.stem.lower()]

    static_files = [f for f in files if "[" not in f.name]
    var_files = [f for f in files if "[" in f.name]

    picked = []

    # Статика: сначала пробируем, потом сортируем по (italic, weight)
    static_meta = []
    for f in static_files:
        meta = probe_font(f, category, reject_stats)
        if meta:
            static_meta.append(meta)

    # Приоритет: (roman_before_italic, weight_priority)
    def sort_key(m: dict):
        italic_prio = 1 if m["italic"] else 0
        w = m["weight"] or 400
        # Регуляр/Medium/Bold — вперёд, экстремальные веса — в конец
        w_prio = min(abs(w - 400) // 100, abs(w - 700) // 100) if w in (300, 400, 500, 600, 700) else 5
        return (italic_prio, w_prio, w, str(m["path"]))

    static_meta.sort(key=sort_key)
    picked.extend(static_meta[:MAX_WEIGHTS_PER_FAMILY])

    # Вариативные: сортируем так же, нарезаем, пока не наберём лимит
    for vf in sorted(var_files, key=lambda p: (0 if "italic" not in p.stem.lower() else 1, str(p))):
        if len(picked) >= MAX_WEIGHTS_PER_FAMILY:
            break
        remaining = MAX_WEIGHTS_PER_FAMILY - len(picked)
        instances = extract_variable_instances(vf, category, reject_stats)
        instances.sort(key=lambda m: (1 if m["italic"] else 0, m["weight"] or 400))
        picked.extend(instances[:remaining])

    return picked[:MAX_WEIGHTS_PER_FAMILY]


# ----------------------------- MAIN -----------------------------

def main():
    if TEMP_DIR.exists():
        shutil.rmtree(TEMP_DIR)
    TEMP_DIR.mkdir(parents=True, exist_ok=True)

    reject_stats = Counter()
    selected: list[dict] = []          # [{"path", "style", "weight", "italic", "family", "source", "license"}]
    seen_hashes: set[str] = set()

    # 1. Google Fonts
    if GFONTS_DIR.exists():
        print("[1/2] Google Fonts...")
        for lic in LICENSE_DIRS:
            lic_dir = GFONTS_DIR / lic
            if not lic_dir.is_dir():
                continue
            for family_dir in sorted(lic_dir.iterdir()):
                if not family_dir.is_dir():
                    continue
                category = metadata_category(family_dir)
                if category in ("SANS_SERIF",) and not INCLUDE_SANS:
                    continue
                if category in ("DISPLAY", "HANDWRITING") and not INCLUDE_UNKNOWN:
                    continue

                for meta in pick_family(family_dir, category, reject_stats):
                    h = md5_file(meta["path"])
                    if h in seen_hashes:
                        reject_stats["duplicate_md5"] += 1
                        continue
                    seen_hashes.add(h)
                    meta["source"] = "gf"
                    meta["license"] = lic
                    selected.append(meta)

    # 2. Windows Fonts
    if INCLUDE_WINDOWS_FONTS and WIN_FONTS_DIR.exists():
        print("[2/2] Windows Fonts...")
        for ext in ("*.ttf", "*.otf"):
            for f in WIN_FONTS_DIR.rglob(ext):
                meta = probe_font(f, None, reject_stats)
                if not meta:
                    continue
                h = md5_file(meta["path"])
                if h in seen_hashes:
                    reject_stats["duplicate_md5"] += 1
                    continue
                seen_hashes.add(h)
                meta["source"] = "win"
                meta["license"] = "system"
                selected.append(meta)

        for ttc in WIN_FONTS_DIR.rglob("*.ttc"):
            for meta in unpack_ttc(ttc, None, reject_stats):
                h = md5_file(meta["path"])
                if h in seen_hashes:
                    reject_stats["duplicate_md5"] += 1
                    continue
                seen_hashes.add(h)
                meta["source"] = "win"
                meta["license"] = "system"
                selected.append(meta)

    # ---- Отчёт ----
    style_counts = Counter(m["style"] for m in selected)
    print(f"\n=== Итог ===")
    print(f"Отобрано файлов: {len(selected)}")
    for s, c in style_counts.items():
        print(f"  {s:8s}: {c}")
    print("\nПричины отказов:")
    for k, v in reject_stats.most_common():
        print(f"  {k:24s}: {v}")

    if not selected or DRY_RUN:
        return

    # ---- Разбиение train/test ----
    random.seed(RANDOM_SEED)
    random.shuffle(selected)
    split_idx = int(len(selected) * TRAIN_RATIO)
    splits = {
        "train": selected[:split_idx],
        "test": selected[split_idx:],
    }

    if CLEAR_OUTPUT_BEFORE_COPY and OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    used_names: set[str] = set()
    manifest_rows = []

    for split_name, items in splits.items():
        for meta in items:
            style_dir = meta["style"] if SPLIT_BY_STYLE else ""
            target_dir = OUTPUT_DIR / style_dir / split_name if SPLIT_BY_STYLE \
                else OUTPUT_DIR / split_name
            target_dir.mkdir(parents=True, exist_ok=True)

            safe = unique_name(sanitize(meta["path"].name), used_names)
            dst = target_dir / safe
            shutil.copy2(meta["path"], dst)

            manifest_rows.append({
                "filename": safe,
                "family": meta.get("family", ""),
                "source": meta.get("source", ""),
                "license": meta.get("license", ""),
                "style": meta["style"],
                "weight": meta.get("weight") or "",
                "italic": int(bool(meta.get("italic"))),
                "split": split_name,
                "style_dir": style_dir if SPLIT_BY_STYLE else "",
            })

    # ---- Манифест ----
    with open(MANIFEST_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "filename", "family", "source", "license", "style",
            "weight", "italic", "split", "style_dir",
        ])
        writer.writeheader()
        writer.writerows(manifest_rows)

    shutil.rmtree(TEMP_DIR, ignore_errors=True)

    print(f"\nСкопировано в {OUTPUT_DIR}")
    print(f"  train={len(splits['train'])}, test={len(splits['test'])}")
    print(f"  Манифест: {MANIFEST_CSV}")
    if SPLIT_BY_STYLE:
        print(f"  Структура: {OUTPUT_DIR}/<style>/<split>/")


if __name__ == "__main__":
    main()