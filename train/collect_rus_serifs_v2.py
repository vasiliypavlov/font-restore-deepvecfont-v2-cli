import os
import shutil
import random
import hashlib
from pathlib import Path
from fontTools.ttLib import TTFont
from fontTools.pens.recordingPen import RecordingPen
from fontTools.varLib.instancer import instantiateVariableFont

# --- НАСТРОЙКИ ---
GFONTS_DIR = Path(r"E:\gfonts\fonts")
WIN_FONTS_DIR = Path(r"C:\Windows\Fonts")
TEMP_VAR_DIR = Path(r"E:\deepvecfont_v2_cli\temp_instanced_serifs")
OUTPUT_DIR = Path(r"E:\deepvecfont_v2_cli\deepvecfont-v2\data\font_ttfs\rus_serif")
LICENSE_DIRS = ["ofl", "apache", "ufl"]

# 64 буквы кириллицы (без Ё/ё, чтобы не терять сотни шрифтов)
CHARSET = "АБВГДЕЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯабвгдежзийклмнопрстуфхцчшщъыьэюя"
REQUIRED_CODEPOINTS = [ord(c) for c in CHARSET]

MAX_CONTOUR_CMDS = 140        # С учетом квадратичных TTF-сплайнов (FontForge потом упростит до <=70)
MAX_WEIGHTS_PER_FAMILY = 6
INCLUDE_ITALIC = False
INCLUDE_WINDOWS_FONTS = True
TARGET_WEIGHTS = [300, 400, 600, 700]  # Насыщенности для нарезки вариативных шрифтов

TRAIN_RATIO = 0.92
RANDOM_SEED = 42
CLEAR_OUTPUT_BEFORE_COPY = True

SERIF_KEYWORDS = [
    "serif", "times", "georgia", "garamond", "baskerville", "bodoni",
    "palatino", "cambria", "constantia", "book", "antiqua", "century",
    "charter", "caslon", "didot", "merriweather", "playfair", "lora",
    "ptserif", "pt_serif", "noto_serif", "notoserif", "libre", "crimson",
    "ebgaramond", "cormorant", "literata", "spectral", "vollkorn", "bitter",
    "sylfaen", "georgia", "garamond", "calisto", "goudy", "perpetua", "rockwell"
]
SANS_KEYWORDS = ["sans", "grotesk", "gothic", "arial", "helvetica", "roboto", "inter", "mono"]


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
    if any(kw in name_lower for kw in SANS_KEYWORDS):
        return False
    if known_serif is not None:
        return known_serif
    if "OS/2" in font and hasattr(font["OS/2"], "panose"):
        serif_style = getattr(font["OS/2"].panose, "bSerifStyle", 0)
        if 2 <= serif_style <= 10:
            return True
    return any(kw in name_lower for kw in SERIF_KEYWORDS)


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
    """Нарезает статические начертания из вариативного шрифта."""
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
                        out_path = TEMP_VAR_DIR / out_name
                        inst.save(out_path)
                        results.append(out_path)
    except Exception:
        pass
    return results


def get_family_candidates(family_dir: Path, known_serif: bool | None) -> list[Path]:
    all_ttfs = [f for f in family_dir.glob("*.ttf") if not f.name.startswith(".")]
    if not INCLUDE_ITALIC:
        all_ttfs = [f for f in all_ttfs if "italic" not in f.stem.lower()]
    if not all_ttfs:
        return []

    static_ttfs = [f for f in all_ttfs if "[" not in f.name]
    var_ttfs = [f for f in all_ttfs if "[" in f.name]

    if static_ttfs:
        return sorted(static_ttfs)[:MAX_WEIGHTS_PER_FAMILY]
    elif var_ttfs:
        return extract_from_variable(sorted(var_ttfs)[0], known_serif)
    return []


def main():
    if TEMP_VAR_DIR.exists():
        shutil.rmtree(TEMP_VAR_DIR)
    TEMP_VAR_DIR.mkdir(parents=True, exist_ok=True)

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
        print("2/2. Сканирование антикв в C:\\Windows\\Fonts...")
        for candidate in sorted(WIN_FONTS_DIR.rglob("*.ttf")):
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
    splits = {"train": selected_fonts[:split_idx], "test": selected_fonts[split_idx:]}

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

    shutil.rmtree(TEMP_VAR_DIR, ignore_errors=True)
    print(f"Скопировано в {OUTPUT_DIR}: train={len(splits['train'])}, test={len(splits['test'])}")


if __name__ == "__main__":
    main()
