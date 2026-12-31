import os
import shutil
import random
import hashlib
from pathlib import Path
from fontTools.ttLib import TTFont, TTCollection
from fontTools.pens.recordingPen import RecordingPen
from fontTools.varLib.instancer import instantiateVariableFont

# --- НАСТРОЙКИ ---
GFONTS_DIR = Path(r"E:\gfonts\fonts")
WIN_FONTS_DIR = Path(r"C:\Windows\Fonts")
TEMP_DIR = Path(r"E:\deepvecfont_v2_cli\temp_extracted_serifs")
OUTPUT_DIR = Path(r"E:\deepvecfont_v2_cli\deepvecfont-v2\data\font_ttfs\rus_serif")
LICENSE_DIRS = ["ofl", "apache", "ufl"]

# 64 буквы кириллицы (без Ё/ё)
CHARSET = "АБВГДЕЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯабвгдежзийклмнопрстуфхцчшщъыьэюя"
REQUIRED_CODEPOINTS = [ord(c) for c in CHARSET]

MAX_CONTOUR_CMDS = 180        # Мягкий фильтр (FontForge упростит квадратичные сплайны в кубические)
MAX_WEIGHTS_PER_FAMILY = 12   # Забираем все доступные начертания семейства
INCLUDE_ITALIC = True         # Включаем курсивы (удваивает базу антикв)
INCLUDE_WINDOWS_FONTS = True
TARGET_WEIGHTS = [250, 300, 400, 500, 600, 700, 800]

TRAIN_RATIO = 0.94            # ~94% в train, ~6% в test
RANDOM_SEED = 42
CLEAR_OUTPUT_BEFORE_COPY = True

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
    "slabo", "sorts", "stix", "tienne", "trirong", "ultra", "unna", "vidaloka"
]

SANS_KEYWORDS = ["sans", "grotesk", "grotesque", "gothic", "arial", "helvetica", "roboto_flex", "inter", "mono", "code"]


def sanitize_filename(name: str) -> str:
    for ch in ["[", "]", ",", " ", "(", ")"]:
        name = name.replace(ch, "_")
    while "__" in name:
        name = name.replace("__", "_")
    return name


def get_file_hash(path: Path) -> str:
    hasher = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def is_family_serif_by_metadata(family_dir: Path) -> bool | None:
    meta_file = family_dir / "METADATA.pb"
    if not meta_file.exists():
        return None
    try:
        content = meta_file.read_text(encoding="utf-8", errors="ignore")
        if 'category: "SERIF"' in content:
            return True
        if 'category:' in content:
            return False
    except Exception:
        pass
    return None


def check_serif_class(font: TTFont, name_lower: str, known_serif: bool | None) -> bool:
    # Явные гротески отсекаем сразу (кроме Roboto Serif и Noto Serif)
    if any(kw in name_lower for kw in SANS_KEYWORDS) and "serif" not in name_lower:
        return False
    if known_serif is not None:
        return known_serif

    # Проверка PANOSE bSerifStyle (2..10 = различные засечки, 11..13 = гротески)
    if "OS/2" in font and hasattr(font["OS/2"], "panose"):
        serif_style = getattr(font["OS/2"].panose, "bSerifStyle", 0)
        if 2 <= serif_style <= 10:
            return True
        if 11 <= serif_style <= 15:
            return False

    # Проверка имени шрифта внутри таблицы name
    internal_name = ""
    if "name" in font:
        for rec in font["name"].names:
            if rec.nameID in (1, 4):
                try:
                    internal_name += " " + rec.toUnicode().lower()
                except Exception:
                    pass

    combined_name = name_lower + " " + internal_name
    if any(kw in combined_name for kw in SANS_KEYWORDS) and "serif" not in combined_name:
        return False
    return any(kw in combined_name for kw in SERIF_KEYWORDS)


def is_font_suitable(ttf_path: Path, known_serif: bool | None = None) -> tuple[bool, str]:
    name_lower = ttf_path.stem.lower()
    try:
        with TTFont(ttf_path, lazy=True) as font:
            if not check_serif_class(font, name_lower, known_serif):
                return False, "not_serif"

            cmap = font.getBestCmap()
            if not cmap:
                return False, "no_cmap"

            glyph_set = font.getGlyphSet()
            pen = RecordingPen()

            for cp in REQUIRED_CODEPOINTS:
                glyph_name = cmap.get(cp)
                if not glyph_name or glyph_name == ".notdef" or glyph_name not in glyph_set:
                    return False, "missing"

                pen.value.clear()
                glyph_set[glyph_name].draw(pen)
                cmd_count = sum(1 for op, _ in pen.value if op in ("moveTo", "lineTo", "curveTo", "qCurveTo"))
                if cmd_count == 0 or cmd_count > MAX_CONTOUR_CMDS:
                    return False, "complexity"

            return True, "ok"
    except Exception:
        return False, "error"


def extract_from_variable(var_ttf: Path, known_serif: bool | None) -> list[Path]:
    ok, _ = is_font_suitable(var_ttf, known_serif=known_serif)
    if not ok:
        return []

    results = []
    try:
        with TTFont(var_ttf) as font:
            if "fvar" not in font:
                return []
            axes = {a.axisTag: (a.minValue, a.maxValue) for a in font["fvar"].axes}
            if "wght" not in axes:
                return []

            min_w, max_w = axes["wght"]
            for w in TARGET_WEIGHTS:
                if min_w <= w <= max_w:
                    with TTFont(var_ttf) as inst_font:
                        inst = instantiateVariableFont(inst_font, {"wght": w}, inplace=False)
                        out_name = sanitize_filename(f"{var_ttf.stem}_w{w}.ttf")
                        out_path = TEMP_DIR / out_name
                        inst.save(out_path)
                        results.append(out_path)
    except Exception:
        pass
    return results


def unpack_ttc(ttc_path: Path) -> list[Path]:
    """Распаковывает .ttc коллекции Windows в отдельные .ttf файлы."""
    extracted = []
    try:
        ttc = TTCollection(ttc_path)
        for idx, font in enumerate(ttc.fonts):
            out_path = TEMP_DIR / sanitize_filename(f"{ttc_path.stem}_sub{idx}.ttf")
            font.save(out_path)
            extracted.append(out_path)
    except Exception:
        pass
    return extracted


def get_family_candidates(family_dir: Path, known_serif: bool | None) -> list[Path]:
    all_files = [
        f for f in list(family_dir.glob("*.ttf")) + list(family_dir.glob("*.otf"))
        if not f.name.startswith(".")
    ]
    if not INCLUDE_ITALIC:
        all_files = [f for f in all_files if "italic" not in f.stem.lower()]
    if not all_files:
        return []

    static_files = [f for f in all_files if "[" not in f.name]
    var_files = [f for f in all_files if "[" in f.name]

    picked = []
    if static_files:
        picked.extend(sorted(static_files)[:MAX_WEIGHTS_PER_FAMILY])

    # Если есть вариативные файлы (например, прямой и Italic), нарезаем оба!
    if var_files and len(picked) < MAX_WEIGHTS_PER_FAMILY:
        for vf in sorted(var_files):
            picked.extend(extract_from_variable(vf, known_serif))
            if len(picked) >= MAX_WEIGHTS_PER_FAMILY:
                break

    return picked[:MAX_WEIGHTS_PER_FAMILY]


def main():
    if TEMP_DIR.exists():
        shutil.rmtree(TEMP_DIR)
    TEMP_DIR.mkdir(parents=True, exist_ok=True)

    selected_fonts = []
    seen_hashes = set()

    if GFONTS_DIR.exists():
        print("1/2. Сканирование и нарезка антикв из Google Fonts...")
        for lic in LICENSE_DIRS:
            lic_path = GFONTS_DIR / lic
            if not lic_path.exists():
                continue
            for family_dir in sorted(lic_path.iterdir()):
                if not family_dir.is_dir():
                    continue
                known_serif = is_family_serif_by_metadata(family_dir)
                if known_serif is False:
                    continue

                for candidate in get_family_candidates(family_dir, known_serif):
                    ok, _ = is_font_suitable(candidate, known_serif=known_serif)
                    if ok:
                        f_hash = get_file_hash(candidate)
                        if f_hash not in seen_hashes:
                            seen_hashes.add(f_hash)
                            selected_fonts.append(("gf", candidate))

    if INCLUDE_WINDOWS_FONTS and WIN_FONTS_DIR.exists():
        print("2/2. Сканирование антикв в C:\\Windows\\Fonts (.ttf, .otf, .ttc)...")
        win_candidates = []
        for ext in ("*.ttf", "*.otf"):
            win_candidates.extend(WIN_FONTS_DIR.rglob(ext))
        for ttc_file in WIN_FONTS_DIR.rglob("*.ttc"):
            win_candidates.extend(unpack_ttc(ttc_file))

        for candidate in sorted(win_candidates):
            if candidate.name.startswith(".") or (not INCLUDE_ITALIC and "italic" in candidate.stem.lower()):
                continue
            ok, _ = is_font_suitable(candidate, known_serif=None)
            if ok:
                f_hash = get_file_hash(candidate)
                if f_hash not in seen_hashes:
                    seen_hashes.add(f_hash)
                    selected_fonts.append(("win", candidate))

    print(f"\nИтого отобрано русских антикв (64 символа): {len(selected_fonts)}")
    if not selected_fonts:
        return

    if CLEAR_OUTPUT_BEFORE_COPY and OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)

    random.seed(RANDOM_SEED)
    random.shuffle(selected_fonts)

    split_idx = int(len(selected_fonts) * TRAIN_RATIO)
    splits = {
        "train": selected_fonts[:split_idx],
        "test": selected_fonts[split_idx:],
    }

    used_names = set()
    for split_name, items in splits.items():
        target_dir = OUTPUT_DIR / split_name
        target_dir.mkdir(parents=True, exist_ok=True)
        for src_tag, src_path in items:
            safe_name = sanitize_filename(src_path.name)
            if safe_name.lower() in used_names:
                safe_name = f"{src_tag}_{src_path.parent.name}_{safe_name}"
            used_names.add(safe_name.lower())
            shutil.copy2(src_path, target_dir / safe_name)

    shutil.rmtree(TEMP_DIR, ignore_errors=True)
    print(f"Скопировано в {OUTPUT_DIR}: train={len(splits['train'])}, test={len(splits['test'])}")


if __name__ == "__main__":
    main()
