import os
import shutil
import random
import hashlib
from pathlib import Path
from fontTools.ttLib import TTFont
from fontTools.pens.recordingPen import RecordingPen

# --- НАСТРОЙКИ ---
GFONTS_DIR = Path(r"E:\gfonts\fonts")
WIN_FONTS_DIR = Path(r"C:\Windows\Fonts")
OUTPUT_DIR = Path(r"E:\deepvecfont_v2_cli\deepvecfont-v2\data\font_ttfs\rus_serif")
LICENSE_DIRS = ["ofl", "apache", "ufl"]

CHARSET = "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯабвгдеёжзийклмнопрстуфхцчшщъыьэюя"
REQUIRED_CODEPOINTS = [ord(c) for c in CHARSET]

MAX_CONTOUR_CMDS = 110        # Увеличенный лимит под засечки (в svg_utils.py ставим MAX_SEQ_LEN = 70)
MAX_WEIGHTS_PER_FAMILY = 6    # Берем больше начертаний (Regular, Medium, SemiBold, Bold, Light...)
INCLUDE_ITALIC = False        # Исключаем курсив, чтобы не ломать геометрию прямых антикв
INCLUDE_WINDOWS_FONTS = True

TRAIN_RATIO = 0.92
RANDOM_SEED = 42
CLEAR_OUTPUT_BEFORE_COPY = True

SERIF_KEYWORDS = [
    "serif", "times", "georgia", "garamond", "baskerville", "bodoni",
    "palatino", "cambria", "constantia", "book", "antiqua", "century",
    "charter", "caslon", "didot", "merriweather", "playfair", "lora",
    "ptserif", "pt_serif", "noto_serif", "notoserif", "libre", "crimson",
    "ebgaramond", "cormorant", "literata", "spectral", "vollkorn", "bitter"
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
    """Проверяет METADATA.pb в Google Fonts на наличие category: 'SERIF'."""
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


def is_font_serif_and_suitable(ttf_path: Path, known_serif: bool | None = None) -> tuple[bool, str]:
    """Проверяет, что шрифт является антиквой и содержит все 66 символов кириллицы."""
    name_lower = ttf_path.stem.lower()
    if any(kw in name_lower for kw in SANS_KEYWORDS):
        return False, "sans keyword"

    try:
        with TTFont(ttf_path, lazy=True) as font:
            # 1. Проверка класса антиквы (если не определено через METADATA.pb)
            if known_serif is False:
                return False, "not serif in metadata"
            elif known_serif is None:
                is_serif = False
                # Проверяем PANOSE bSerifStyle в таблице OS/2 (значения 2..10 означают различные типы засечек)
                if "OS/2" in font and hasattr(font["OS/2"], "panose"):
                    serif_style = getattr(font["OS/2"].panose, "bSerifStyle", 0)
                    if 2 <= serif_style <= 10:
                        is_serif = True
                # Дополнительная проверка по имени файла/семейства
                if not is_serif and any(kw in name_lower for kw in SERIF_KEYWORDS):
                    is_serif = True

                if not is_serif:
                    return False, "not detected as serif"

            # 2. Проверка наличия всех 66 букв и сложности контуров
            cmap = font.getBestCmap()
            if not cmap:
                return False, "no cmap"

            glyph_set = font.getGlyphSet()
            pen = RecordingPen()

            for cp in REQUIRED_CODEPOINTS:
                glyph_name = cmap.get(cp)
                if not glyph_name or glyph_name == ".notdef" or glyph_name not in glyph_set:
                    return False, f"missing U+{cp:04X}"

                pen.value.clear()
                glyph_set[glyph_name].draw(pen)
                cmd_count = sum(1 for op, _ in pen.value if op in ("moveTo", "lineTo", "curveTo", "qCurveTo"))
                if cmd_count == 0 or cmd_count > MAX_CONTOUR_CMDS:
                    return False, f"complexity {cmd_count} > {MAX_CONTOUR_CMDS}"

            return True, "ok"
    except Exception as e:
        return False, f"error: {e}"


def pick_family_ttfs(family_dir: Path) -> list[Path]:
    all_ttfs = [f for f in family_dir.glob("*.ttf") if not f.name.startswith(".") and "[" not in f.name]
    if not INCLUDE_ITALIC:
        all_ttfs = [f for f in all_ttfs if "italic" not in f.stem.lower()]
    if not all_ttfs:
        return []

    picked = []
    priority_tags = ["regular", "-medium", "-semibold", "-bold", "bold", "-light"]
    for tag in priority_tags:
        for f in sorted(all_ttfs):
            if f not in picked and f.stem.lower().endswith(tag):
                picked.append(f)
                break
        if len(picked) >= MAX_WEIGHTS_PER_FAMILY:
            break

    if len(picked) < MAX_WEIGHTS_PER_FAMILY:
        for f in sorted(all_ttfs):
            if f not in picked:
                picked.append(f)
            if len(picked) >= MAX_WEIGHTS_PER_FAMILY:
                break

    return picked[:MAX_WEIGHTS_PER_FAMILY]


def main():
    selected_fonts = []
    seen_hashes = set()
    stats = {"not_serif": 0, "missing": 0, "complexity": 0, "duplicate": 0}

    if GFONTS_DIR.exists():
        print("1/2. Поиск русских антикв в Google Fonts...")
        for lic in LICENSE_DIRS:
            lic_path = GFONTS_DIR / lic
            if not lic_path.exists():
                continue
            for family_dir in sorted(lic_path.iterdir()):
                if not family_dir.is_dir():
                    continue
                known_serif = is_family_serif_by_metadata(family_dir)
                if known_serif is False:
                    stats["not_serif"] += 1
                    continue

                for candidate in pick_family_ttfs(family_dir):
                    ok, reason = is_font_serif_and_suitable(candidate, known_serif=known_serif)
                    if ok:
                        f_hash = get_file_hash(candidate)
                        if f_hash not in seen_hashes:
                            seen_hashes.add(f_hash)
                            selected_fonts.append(("gf", candidate))
                        else:
                            stats["duplicate"] += 1
                    elif "missing" in reason:
                        stats["missing"] += 1
                    elif "complexity" in reason:
                        stats["complexity"] += 1
                    else:
                        stats["not_serif"] += 1

    if INCLUDE_WINDOWS_FONTS and WIN_FONTS_DIR.exists():
        print("2/2. Поиск русских антикв в C:\\Windows\\Fonts...")
        win_ttfs = [
            f for f in WIN_FONTS_DIR.rglob("*.ttf")
            if not f.name.startswith(".") and (INCLUDE_ITALIC or "italic" not in f.stem.lower())
        ]
        for candidate in sorted(win_ttfs):
            ok, reason = is_font_serif_and_suitable(candidate, known_serif=None)
            if ok:
                f_hash = get_file_hash(candidate)
                if f_hash not in seen_hashes:
                    seen_hashes.add(f_hash)
                    selected_fonts.append(("win", candidate))
                else:
                    stats["duplicate"] += 1
            elif "missing" in reason:
                stats["missing"] += 1
            elif "complexity" in reason:
                stats["complexity"] += 1
            else:
                stats["not_serif"] += 1

    print(f"\nИтого отобрано русских антикв: {len(selected_fonts)}")
    print(f"  Отсеяно (не антиква): {stats['not_serif']}")
    print(f"  Отсеяно (нет полной кириллицы): {stats['missing']}")
    print(f"  Отсеяно (слишком сложные контуры > {MAX_CONTOUR_CMDS}): {stats['complexity']}")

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

    print(f"\nСкопировано в {OUTPUT_DIR}: train={len(splits['train'])}, test={len(splits['test'])}")


if __name__ == "__main__":
    main()
