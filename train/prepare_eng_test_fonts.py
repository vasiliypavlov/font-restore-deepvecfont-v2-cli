import random
import shutil
import hashlib
from pathlib import Path
from fontTools.ttLib import TTFont
from fontTools.pens.recordingPen import RecordingPen

# --- НАСТРОЙКИ ---
GFONTS_DIR = Path(r"E:\gfonts\fonts")
WIN_FONTS_DIR = Path(r"C:\Windows\Fonts")
OUTPUT_TEST_DIR = Path(r"E:\deepvecfont_v2_cli\deepvecfont-v2\data\font_ttfs\eng\test")
LICENSE_DIRS = ["ofl", "apache", "ufl"]

# Стандартный набор латиницы (52 символа: A-Z, a-z)
CHARSET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
REQUIRED_CODEPOINTS = [ord(c) for c in CHARSET]

MAX_TEST_FONTS = 5            # Сколько шрифтов отобрать для быстрого теста
MAX_CONTOUR_CMDS = 55         # Лимит сложности контуров (под MAX_SEQ_LEN=50 в eng-чекпоинте)
INCLUDE_ITALIC = False        # Для чистого теста берем только прямые начертания
INCLUDE_WINDOWS_FONTS = True  # Использовать системные шрифты Windows, если не хватило Google Fonts
CLEAR_OUTPUT_BEFORE_COPY = True
RANDOM_SEED = 42


def sanitize_filename(name: str) -> str:
    """Убирает квадратные скобки, запятые и пробелы из имен файлов."""
    for ch in ["[", "]", ",", " ", "(", ")"]:
        name = name.replace(ch, "_")
    while "__" in name:
        name = name.replace("__", "_")
    return name


def get_file_hash(path: Path) -> str:
    """Считает MD5 файла для защиты от дубликатов."""
    hasher = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def is_font_suitable(ttf_path: Path) -> tuple[bool, str]:
    """Проверяет наличие всех 52 символов латиницы и базовую сложность контуров."""
    try:
        with TTFont(ttf_path, lazy=True) as font:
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


def pick_regular_ttf(family_dir: Path) -> Path | None:
    """Выбирает одно базовое статическое начертание (предпочтительно Regular) из семейства."""
    all_ttfs = [f for f in family_dir.glob("*.ttf") if not f.name.startswith(".") and "[" not in f.name]
    if not INCLUDE_ITALIC:
        all_ttfs = [f for f in all_ttfs if "italic" not in f.stem.lower()]
    if not all_ttfs:
        return None

    for f in sorted(all_ttfs):
        if f.stem.lower().endswith("regular"):
            return f
    return sorted(all_ttfs)[0]


def main():
    candidates = []

    # 1. Собираем кандидатов из Google Fonts
    if GFONTS_DIR.exists():
        for lic in LICENSE_DIRS:
            lic_path = GFONTS_DIR / lic
            if not lic_path.exists():
                continue
            for family_dir in lic_path.iterdir():
                if family_dir.is_dir():
                    picked = pick_regular_ttf(family_dir)
                    if picked:
                        candidates.append(("gf", picked))

    # 2. Добавляем кандидатов из системных шрифтов Windows
    if INCLUDE_WINDOWS_FONTS and WIN_FONTS_DIR.exists():
        for f in WIN_FONTS_DIR.rglob("*.ttf"):
            if f.name.startswith("."):
                continue
            if not INCLUDE_ITALIC and "italic" in f.stem.lower():
                continue
            candidates.append(("win", f))

    # Перемешиваем кандидатов, чтобы выбрать случайные, но воспроизводимые шрифты
    random.seed(RANDOM_SEED)
    random.shuffle(candidates)

    selected_fonts = []
    seen_hashes = set()

    print(f"Поиск {MAX_TEST_FONTS} подходящих латинских шрифтов...")
    for src_tag, path in candidates:
        ok, _ = is_font_suitable(path)
        if not ok:
            continue

        f_hash = get_file_hash(path)
        if f_hash in seen_hashes:
            continue

        seen_hashes.add(f_hash)
        selected_fonts.append((src_tag, path))
        print(f"  [{len(selected_fonts)}/{MAX_TEST_FONTS}] Найден ({src_tag}): {path.name}")

        if len(selected_fonts) >= MAX_TEST_FONTS:
            break

    if not selected_fonts:
        print("Подходящие шрифты не найдены. Проверьте пути GFONTS_DIR и WIN_FONTS_DIR.")
        return

    if CLEAR_OUTPUT_BEFORE_COPY and OUTPUT_TEST_DIR.exists():
        shutil.rmtree(OUTPUT_TEST_DIR)
    OUTPUT_TEST_DIR.mkdir(parents=True, exist_ok=True)

    used_names = set()
    for src_tag, src_path in selected_fonts:
        safe_name = sanitize_filename(src_path.name)
        if safe_name.lower() in used_names:
            safe_name = f"{src_tag}_{src_path.parent.name}_{safe_name}"
        used_names.add(safe_name.lower())

        shutil.copy2(src_path, OUTPUT_TEST_DIR / safe_name)

    print(f"\nГотово! {len(selected_fonts)} шрифтов скопированы в:\n  {OUTPUT_TEST_DIR}")


if __name__ == "__main__":
    main()
