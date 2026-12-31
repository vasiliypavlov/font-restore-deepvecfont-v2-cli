#!/usr/bin/env python3
"""
collect_cyrillic_fonts.py — универсальный сборщик кириллических шрифтов
для обучения DeepVecFont-v2.

Ищет шрифты рекурсивно в указанных папках. Структура папок произвольная.
Скрипт сам классифицирует начертания (serif/sans), дедуплицирует по
семантике (family, weight, italic) и по MD5, режет слишком сложные глифы
и слишком крупные файлы, и раскладывает результат в train/test.

Примеры запуска:
    # Одна папка
    python collect_cyrillic_fonts.py --fonts-dir E:\\gfonts\\fonts

    # Несколько папок
    python collect_cyrillic_fonts.py ^
        --fonts-dir E:\\gfonts\\fonts ^
        --fonts-dir C:\\Windows\\Fonts ^
        --fonts-dir D:\\my_fonts

    # Автодобавление Windows Fonts (если папка существует)
    python collect_cyrillic_fonts.py --fonts-dir E:\\gfonts\\fonts --add-win-fonts

    # Предпросмотр без копирования
    python collect_cyrillic_fonts.py --fonts-dir E:\\gfonts\\fonts --dry-run

    # Только антиква, без вариативных шрифтов
    python collect_cyrillic_fonts.py --fonts-dir E:\\gfonts\\fonts ^
        --no-sans --no-unknown --no-variables
        
        
    python collect_rus_serifs_v8 --fonts-dir E:\gfonts\fonts --fonts-dir E:\gfonts\fonts3 --dry-run --split-by-style
"""

import argparse
import os
import sys
import csv
import time
import logging
import warnings
import shutil
import random
import hashlib
from pathlib import Path
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

from fontTools.ttLib import TTFont, TTCollection
from fontTools.pens.recordingPen import DecomposingRecordingPen
from fontTools.varLib.instancer import instantiateVariableFont

# --- подавляем шум fontTools ---
logging.getLogger("fontTools").setLevel(logging.ERROR)
logging.getLogger("fontTools.ttLib").setLevel(logging.ERROR)
logging.getLogger("fontTools.varLib").setLevel(logging.ERROR)
warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent

# 64 буквы кириллицы (без Ё/ё)
CHARSET = "АБВГДЕЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯабвгдежзийклмнопрстуфхцчшщъыьэюя"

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

# ----------------------------- КОНФИГ ВОРКЕРОВ -----------------------------
_CFG: dict | None = None

def init_worker(cfg: dict):
    global _CFG
    _CFG = cfg


# ----------------------------- УТИЛИТЫ -----------------------------

def sanitize(name: str) -> str:
    for ch in "[] ,()":
        name = name.replace(ch, "_")
    while "__" in name:
        name = name.replace("__", "_")
    return name.strip("_")


def unique_name(name: str, used: set, max_len: int = 100) -> str:
    if "." in name:
        base, ext = name.rsplit(".", 1); ext = "." + ext
    else:
        base, ext = name, ""
    base = base[:max_len]
    cand = base + ext
    i = 1
    while cand.lower() in used:
        cand = f"{base}_{i}{ext}"; i += 1
    used.add(cand.lower())
    return cand


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _worker_temp_dir() -> Path:
    d = Path(_CFG["temp_root"]) / f"pid_{os.getpid()}"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ----------------------------- МЕТАДАННЫЕ ШРИФТА -----------------------------

def detect_category(font_path: Path) -> str | None:
    """Ищет METADATA.pb в родительской или дедушкиной папке (Google Fonts hint)."""
    for ancestor in (font_path.parent, font_path.parent.parent):
        meta = ancestor / "METADATA.pb"
        if meta.exists():
            try:
                content = meta.read_text(encoding="utf-8", errors="ignore")
                for cat in ("SERIF", "SANS_SERIF", "DISPLAY", "HANDWRITING", "MONOSPACE"):
                    if f'category: "{cat}"' in content:
                        return cat
            except Exception:
                pass
            return None
    return None


def font_family_name(font: TTFont) -> str:
    """nameID 16 (typographic family) → nameID 1 (family)."""
    if "name" not in font:
        return ""
    for nid in (16, 1):
        for rec in font["name"].names:
            if rec.nameID == nid:
                try:
                    val = rec.toUnicode().strip()
                    if val and len(val) >= 2:
                        return val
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


# ----------------------------- ПРОВЕРКА -----------------------------

def probe_font(ttf_path: Path, category: str | None, force_kind: str | None = None):
    """Открывает шрифт, проверяет пригодность. Возвращает (meta_or_None, reason)."""
    cfg = _CFG
    name_lower = ttf_path.stem.lower()

    try:
        with TTFont(ttf_path, lazy=True) as font:
            style = classify_style(font, name_lower, category)

            if style == "sans"    and not cfg["include_sans"]:    return None, "style_excluded"
            if style == "serif"   and not cfg["include_serif"]:   return None, "style_excluded"
            if style == "unknown" and not cfg["include_unknown"]: return None, "style_excluded"

            italic = font_is_italic(font, name_lower)
            if italic and not cfg["include_italic"]:
                return None, "italic_excluded"

            cmap = font.getBestCmap()
            if not cmap:
                return None, "no_cmap"

            glyph_set = font.getGlyphSet()
            pen = DecomposingRecordingPen(glyph_set)
            for cp in cfg["required_codepoints"]:
                gname = cmap.get(cp)
                if not gname or gname == ".notdef" or gname not in glyph_set:
                    return None, "missing_glyph"
                pen.value.clear()
                glyph_set[gname].draw(pen)
                n = sum(1 for op, _ in pen.value
                        if op in ("moveTo", "lineTo", "curveTo", "qCurveTo"))


            if force_kind:
                kind = force_kind
            elif "fvar" in font:
                kind = "variable_font"
            else:
                kind = "static"

            return {
                "path":     ttf_path,
                "style":    style,
                "weight":   font_weight(font),
                "italic":   italic,
                "family":   font_family_name(font),
                "kind":     kind,
                "category": category,
                "md5":      md5_file(ttf_path),
            }, None
    except Exception:
        return None, "error"


def instantiate_variable(var_path: Path, category: str | None):
    """Нарезает вариативный шрифт на TARGET_WEIGHTS инстансы. Возвращает (metas, stats)."""
    cfg = _CFG
    out = []
    stats = Counter()
    try:
        with TTFont(var_path) as font:
            if "fvar" not in font:
                return out, stats
            axes = {a.axisTag: (a.minValue, a.maxValue) for a in font["fvar"].axes}
            if len(axes) > cfg["max_variable_axes"]:
                stats["too_many_axes"] += 1
                return out, stats
            if "wght" not in axes:
                return out, stats
            min_w, max_w = axes["wght"]
            base_name = sanitize(var_path.stem)
            wdir = _worker_temp_dir()

            for w in cfg["variable_weights"]:
                if not (min_w <= w <= max_w):
                    continue
                try:
                    with TTFont(var_path) as inst_font:
                        inst = instantiateVariableFont(
                            inst_font, {"wght": w},
                            inplace=False, updateFontNames=False,
                        )
                        out_path = wdir / f"{base_name}_w{w}.ttf"
                        inst.save(out_path)
                    meta, reason = probe_font(
                        out_path, category, force_kind="variable_instance"
                    )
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
    """Распаковывает TTC с pre-check по cmap (пропускает CJK без кириллицы)."""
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
            meta, reason = probe_font(out_path, category, force_kind="ttc")
            if meta:
                out.append(meta)
            elif reason:
                stats[reason] += 1
    except Exception:
        stats["ttc_open_error"] += 1
    return out, stats


# ----------------------------- ВОРКЕР -----------------------------

def worker_process_file(path_str: str):
    """Обрабатывает один файл. Возвращает (metas, stats)."""
    path = Path(path_str)
    stats = Counter()

    try:
        size_mb = path.stat().st_size / (1024 * 1024)
        if size_mb > _CFG["max_file_size_mb"]:
            return [], Counter({"too_large": 1})
    except OSError:
        return [], Counter({"stat_error": 1})

    category = detect_category(path)

    if path.suffix.lower() == ".ttc":
        return unpack_ttc(path, category)

    meta, reason = probe_font(path, category)
    if meta is None:
        if reason:
            stats[reason] += 1
        return [], stats

    # Если вариативный — нарезаем и возвращаем инстансы (базовый meta не нужен)
    if meta["kind"] == "variable_font":
        if not _CFG["include_variables"]:
            stats["variable_skipped_disabled"] += 1
            return [], stats
        instances, inst_stats = instantiate_variable(path, category)
        stats.update(inst_stats)
        return instances, stats

    return [meta], stats


# ----------------------------- ДЕДУП + СЕМАНТИЧЕСКАЯ РЕДУКЦИЯ -----------------------------

def dedup_and_reduce(items: list[dict], max_weights: int):
    """
    1. Сортирует по (family, static-before-variable, roman-before-italic, weight).
    2. Дедуплицирует по (family, weight, italic), оставляя static поверх variable.
    3. Ограничивает количество начертаний на семейство до max_weights.
    """
    def sort_key(m):
        fam = (m.get("family") or f"__single__{m['path']}").lower()
        kind_p = 0 if m["kind"] in ("static", "ttc") else 1
        italic_p = 1 if m["italic"] else 0
        w = m["weight"] or 400
        w_p = 0 if w in (400, 700) else 1
        return (fam, kind_p, italic_p, w_p, w, str(m["path"]))

    items.sort(key=sort_key)

    # Dedup по семантике
    seen_keys = set()
    deduped = []
    stats = Counter()
    for m in items:
        fam = (m.get("family") or f"__single__{m['path']}").lower()
        key = (fam, m["weight"] or 400, m["italic"])
        if key in seen_keys:
            stats["duplicate_weight"] += 1
            continue
        seen_keys.add(key)
        deduped.append(m)

    # Cap per family
    by_family = defaultdict(list)
    for m in deduped:
        fam = (m.get("family") or f"__single__{m['path']}").lower()
        by_family[fam].append(m)

    result = []
    for fam, flist in by_family.items():
        if len(flist) > max_weights:
            stats["family_cap"] += len(flist) - max_weights
            flist = flist[:max_weights]
        result.extend(flist)

    return result, stats


# ----------------------------- CLI -----------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Универсальный сборщик кириллических шрифтов.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # --- источники ---
    p.add_argument("--fonts-dir", action="append", required=True,
                   metavar="DIR",
                   help="Папка со шрифтами (сканируется рекурсивно). "
                        "Можно указать несколько раз.")
    p.add_argument("--add-win-fonts", action="store_true",
                   help="Добавить системную папку Windows Fonts (если существует).")

    # --- пути вывода ---
    p.add_argument("--output", default="data/font_ttfs/cyr",
                   help="Выходная папка. Относительный путь — от расположения скрипта.")
    p.add_argument("--temp", default="temp_extracted",
                   help="Временная папка. Относительный путь — от расположения скрипта.")

    # --- поведение ---
    p.add_argument("--dry-run", action="store_true",
                   help="Только подсчёт, без копирования.")
    p.add_argument("--keep-existing", action="store_true",
                   help="Не удалять OUTPUT перед копированием.")
    p.add_argument("--workers", type=int, default=0,
                   help="Число воркеров. 0 → auto.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train-ratio", type=float, default=0.94)
    p.add_argument("--progress-every", type=int, default=100)
    p.add_argument("--slow-log", type=float, default=20.0,
                   help="Печатать файлы, обрабатываемые дольше N секунд.")

    # --- фильтры ---
    p.add_argument("--max-contour-cmds", type=int, default=180)
    p.add_argument("--max-weights", type=int, default=12,
                   help="Максимум начертаний на одно семейство (по nameID).")
    p.add_argument("--max-file-size-mb", type=float, default=10.0,
                   help="Файлы крупнее — пропускаются (CJK и т.п.).")
    p.add_argument("--max-variable-axes", type=int, default=4,
                   help="Вариативные шрифты с большим числом осей — пропускаются.")
    p.add_argument("--variable-weights",
                   type=lambda s: [int(x) for x in s.split(",")],
                   default=[400, 700],
                   help="Веса инстансов для вариативных шрифтов, через запятую.")

    p.add_argument("--no-italic",     action="store_true")
    p.add_argument("--no-variables",  action="store_true",
                   help="Не обрабатывать вариативные шрифты вообще.")
    p.add_argument("--no-serif",      action="store_true")
    p.add_argument("--no-sans",       action="store_true")
    p.add_argument("--no-unknown",    action="store_true")
    p.add_argument("--no-split-by-style", action="store_true")
    return p.parse_args()


def _resolve(p: str | Path, base: Path) -> Path:
    p = Path(p).expanduser()
    return p if p.is_absolute() else (base / p).resolve()


# ----------------------------- MAIN -----------------------------

def main():
    args = parse_args()

    sources: list[Path] = []
    for s in args.fonts_dir:
        p = Path(s).expanduser().resolve()
        if not p.is_dir():
            print(f"ERROR: --fonts-dir не найден: {p}", file=sys.stderr)
            sys.exit(1)
        sources.append(p)

    if args.add_win_fonts:
        win_fonts = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "Fonts"
        if win_fonts.is_dir():
            sources.append(win_fonts)
        else:
            print(f"WARNING: Windows Fonts не найдено ({win_fonts}) — пропуск.")

    output_dir = _resolve(args.output, SCRIPT_DIR)
    temp_root  = _resolve(args.temp,   SCRIPT_DIR)

    if temp_root.exists():
        shutil.rmtree(temp_root)
    temp_root.mkdir(parents=True, exist_ok=True)

    cfg = {
        "max_contour_cmds":    args.max_contour_cmds,
        "include_italic":      not args.no_italic,
        "variable_weights":    args.variable_weights,
        "max_variable_axes":   args.max_variable_axes,
        "max_file_size_mb":    args.max_file_size_mb,
        "include_serif":       not args.no_serif,
        "include_sans":        not args.no_sans,
        "include_unknown":     not args.no_unknown,
        "include_variables":   not args.no_variables,
        "temp_root":           str(temp_root),
        "required_codepoints": [ord(c) for c in CHARSET],
    }

    n_workers = args.workers if args.workers > 0 \
                else min((os.cpu_count() or 4) - 1, 12)

    # ---------- удаление дублей источников (до печати шапки) ----------
    seen_src = set()
    unique_sources = []
    for s in sources:
        key = str(s).lower()          # sources уже resolved
        if key in seen_src:
            print(f"WARNING: дубль источника пропущен: {s}")
            continue
        seen_src.add(key)
        unique_sources.append(s)
    sources = unique_sources

    # ---------- шапка ----------
    print("=" * 62)
    print(f"Воркеров    : {n_workers} (CPU: {os.cpu_count()})")
    print(f"Источники   :")
    for s in sources:
        print(f"              {s}")
    print(f"TEMP_ROOT   : {temp_root}")
    print(f"OUTPUT_DIR  : {output_dir}")
    print(f"Стили       : serif={cfg['include_serif']}, "
          f"sans={cfg['include_sans']}, unknown={cfg['include_unknown']}")
    print(f"Вариативные : {'обрабатываются' if cfg['include_variables'] else 'пропускаются'}")
    print(f"Dry run     : {args.dry_run}")
    print("=" * 62)

    font_files: list[tuple[Path, Path]] = []
    for src in sources:
        before = len(font_files)
        for ext in ("*.ttf", "*.otf", "*.ttc"):
            for f in src.rglob(ext):
                if not f.name.startswith("."):
                    font_files.append((f, src))
        print(f"  {src}: найдено {len(font_files) - before} файлов")

    if not font_files:
        print("Ничего не найдено. Выход.")
        return

    # ---------- Фаза 1: параллельная обработка ----------
    print(f"\nОбработка {len(font_files)} файлов...")
    t_start = time.time()
    reject_stats = Counter()
    selected: list[dict] = []

    done = 0
    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=init_worker,
        initargs=(cfg,),
    ) as ex:
        fut_to_src = {ex.submit(worker_process_file, str(f)): src
                      for f, src in font_files}

        for fut in as_completed(fut_to_src):
            done += 1
            src = fut_to_src[fut]
            t0 = time.time()
            try:
                metas, stats = fut.result()
            except Exception:
                reject_stats["worker_error"] += 1
                continue
            dt = time.time() - t0

            if dt > args.slow_log:
                # Имя файла восстанавливаем из метаданных (или пропускаем)
                fname = metas[0]["path"].name if metas else "?"
                print(f"  [SLOW {dt:5.1f}s] {fname}")

            reject_stats.update(stats)
            for m in metas:
                m["source"] = str(src)
                selected.append(m)

            if done % args.progress_every == 0:
                elapsed = time.time() - t_start
                eta = elapsed / done * (len(font_files) - done)
                print(f"  ...{done:5d}/{len(font_files)}  "
                      f"найдено {len(selected):4d}  "
                      f"elapsed {elapsed:5.0f}s  eta {eta:5.0f}s")

    # ---------- дедуп по MD5 ----------
    uniq_md5 = {}
    for m in selected:
        if m["md5"] in uniq_md5:
            reject_stats["duplicate_md5"] += 1
        else:
            uniq_md5[m["md5"]] = m
    selected = list(uniq_md5.values())

    # ---------- семантический дедуп + cap по семействам ----------
    selected, dd_stats = dedup_and_reduce(selected, args.max_weights)
    reject_stats.update(dd_stats)

    # ---------- отчёт ----------
    style_counts = Counter(m["style"] for m in selected)
    kind_counts  = Counter(m["kind"]  for m in selected)

    print(f"\n=== Итог ===")
    print(f"Уникальных файлов: {len(selected)}")
    print("По стилю:")
    for s in ("serif", "sans", "unknown"):
        if s in style_counts:
            print(f"  {s:8s}: {style_counts[s]}")
    print("По типу:")
    for k, c in kind_counts.most_common():
        print(f"  {k:18s}: {c}")
    print("\nПричины отказов:")
    for k, v in reject_stats.most_common():
        print(f"  {k:24s}: {v}")

    if args.dry_run or not selected:
        print(f"\nDRY RUN или пустой результат — копирование пропущено.")
        print(f"TEMP_ROOT остался: {temp_root}")
        return

    # ---------- train/test ----------
    random.seed(args.seed)
    random.shuffle(selected)
    split_idx = int(len(selected) * args.train_ratio)
    splits = {"train": selected[:split_idx], "test": selected[split_idx:]}

    if not args.keep_existing and output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    split_by_style = not args.no_split_by_style
    used_names: set[str] = set()
    rows = []
    for split_name, items in splits.items():
        for m in items:
            style_dir = m["style"] if split_by_style else ""
            target = (output_dir / style_dir / split_name) if split_by_style \
                     else (output_dir / split_name)
            target.mkdir(parents=True, exist_ok=True)
            safe = unique_name(sanitize(m["path"].name), used_names)
            shutil.copy2(m["path"], target / safe)
            rows.append({
                "filename":  safe,
                "family":    m.get("family", ""),
                "source":    m.get("source", ""),
                "kind":      m["kind"],
                "style":     m["style"],
                "weight":    m.get("weight") or "",
                "italic":    int(bool(m.get("italic"))),
                "split":     split_name,
                "style_dir": style_dir,
            })

    manifest = output_dir / "manifest.csv"
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "filename", "family", "source", "kind", "style",
            "weight", "italic", "split", "style_dir",
        ])
        w.writeheader()
        w.writerows(rows)

    shutil.rmtree(temp_root, ignore_errors=True)
    print(f"\nСкопировано в {output_dir}")
    print(f"  train={len(splits['train'])}, test={len(splits['test'])}")
    print(f"  Манифест: {manifest}")


if __name__ == "__main__":
    main()