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
OUTPUT_DIR = Path(r"E:\deepvecfont_v2_cli\deepvecfont-v2\data\font_ttfs\rus")
LICENSE_DIRS = ["ofl", "apache", "ufl"]

CHARSET = "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯабвгдеёжзийклмнопрстуфхцчшщъыьэюя"
REQUIRED_CODEPOINTS = [ord(c) for c in CHARSET]

MAX_CONTOUR_CMDS = 80         # Мягкий лимит для TrueType-сплайнов (точные >50 отсеет write_data_to_dirs.py)
MAX_WEIGHTS_PER_FAMILY = 4    # До 4 начертаний на семейство (Regular, Bold, Italic, Light/Medium)
INCLUDE_ITALIC = True         # Включаем курсивные начертания
INCLUDE_WINDOWS_FONTS = True  # Добавляем системные шрифты Windows (много классических антикв)

TRAIN_RATIO = 0.92            # 92% в train, 8% в test
RANDOM_SEED = 42
CLEAR_OUTPUT_BEFORE_COPY = True


def sanitize_filename(name: str) -> str:
    """Убирает квадратные скобки, запятые и пробелы из имен файлов."""
    for ch in ["[", "]", ",", " ", "(", ")"]:
        name = name.replace(ch, "_")
    while "__" in name:
        name = name.replace("__", "_")
    return name


def get_file_hash(path: Path) -> str:
    """Считает MD5 файла для защиты от дубликатов между Windows и Google Fonts."""
    hasher = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def is_font_suitable(ttf_path: Path) -> tuple[bool, str]:
    """Проверяет наличие всех 66 символов кириллицы и базовую сложность контуров."""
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


def pick_family_ttfs(family_dir: Path) -> list[Path]:
    """Выбирает до MAX_WEIGHTS_PER_FAMILY начертаний из папки семейства Google Fonts."""
    all_ttfs = [f for f in family_dir.glob("*.ttf") if not f.name.startswith(".")]
    if not all_ttfs:
        return []

    if not INCLUDE_ITALIC:
        all_ttfs = [f for f in all_ttfs if "italic" not in f.stem.lower()]
        if not all_ttfs:
            return []

    static_ttfs = [f for f in all_ttfs if "[" not in f.name]
    var_ttfs = [f for f in all_ttfs if "[" in f.name]

    picked = []

    if static_ttfs:
        # Приоритетные начертания: Regular, Bold, Italic, Light/Medium
        priority_tags = ["regular", "-bold", "bold", "-italic", "italic", "-medium", "-light"]
        for tag in priority_tags:
            for f in sorted(static_ttfs):
                if f not in picked and f.stem.lower().endswith(tag):
                    picked.append(f)
                    break
            if len(picked) >= MAX_WEIGHTS_PER_FAMILY:
                break

        # Если набрали меньше лимита, добираем оставшимися статическими файлами семейства
        if len(picked) < MAX_WEIGHTS_PER_FAMILY:
            for f in sorted(static_ttfs):
                if f not in picked:
                    picked.append(f)
                if len(picked) >= MAX_WEIGHTS_PER_FAMILY:
                    break

    elif var_ttfs:
        # Для вариативных берем прямой и при наличии наклонный (Italic)
        for f in sorted(var_ttfs):
            picked.append(f)
            if len(picked) >= 2:
                break

    return picked[:MAX_WEIGHTS_PER_FAMILY]


def main():
    selected_fonts = []
    seen_hashes = set()
    skipped_stats = {"missing": 0, "complexity": 0, "duplicate": 0, "other": 0}
    scanned_gfonts = 0
    scanned_win = 0

    # 1. Сканируем Google Fonts
    if GFONTS_DIR.exists():
        print("1/2. Сканирование Google Fonts...")
        for lic in LICENSE_DIRS:
            lic_path = GFONTS_DIR / lic
            if not lic_path.exists():
                continue

            for family_dir in sorted(lic_path.iterdir()):
                if not family_dir.is_dir():
                    continue

                scanned_gfonts += 1
                candidates = pick_family_ttfs(family_dir)
                for candidate in candidates:
                    ok, reason = is_font_suitable(candidate)
                    if ok:
                        f_hash = get_file_hash(candidate)
                        if f_hash not in seen_hashes:
                            seen_hashes.add(f_hash)
                            selected_fonts.append(("gf", candidate))
                        else:
                            skipped_stats["duplicate"] += 1
                    else:
                        if "missing" in reason:
                            skipped_stats["missing"] += 1
                        elif "complexity" in reason:
                            skipped_stats["complexity"] += 1
                        else:
                            skipped_stats["other"] += 1

    # 2. Сканируем системные шрифты Windows
    if INCLUDE_WINDOWS_FONTS and WIN_FONTS_DIR.exists():
        print("2/2. Сканирование C:\\Windows\\Fonts...")
        win_ttfs = [
            f for f in WIN_FONTS_DIR.rglob("*.ttf")
            if not f.name.startswith(".") and (INCLUDE_ITALIC or "italic" not in f.stem.lower())
        ]
        for candidate in sorted(win_ttfs):
            scanned_win += 1
            ok, reason = is_font_suitable(candidate)
            if ok:
                f_hash = get_file_hash(candidate)
                if f_hash not in seen_hashes:
                    seen_hashes.add(f_hash)
                    selected_fonts.append(("win", candidate))
                else:
                    skipped_stats["duplicate"] += 1
            else:
                if "missing" in reason:
                    skipped_stats["missing"] += 1
                elif "complexity" in reason:
                    skipped_stats["complexity"] += 1
                else:
                    skipped_stats["other"] += 1

    gf_count = sum(1 for src, _ in selected_fonts if src == "gf")
    win_count = sum(1 for src, _ in selected_fonts if src == "win")

    print(f"\nРезультаты сканирования:")
    print(f"  Проверено семейств Google Fonts: {scanned_gfonts} (отобрано начертаний: {gf_count})")
    print(f"  Проверено файлов Windows Fonts: {scanned_win} (отобрано начертаний: {win_count})")
    print(f"  ИТОГО уникальных шрифтов для датасета: {len(selected_fonts)}")
    print(f"  Отсеяно (нет полной кириллицы): {skipped_stats['missing']}")
    print(f"  Отсеяно (сложные контуры > {MAX_CONTOUR_CMDS}): {skipped_stats['complexity']}")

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

            dst_path = target_dir / safe_name
            shutil.copy2(src_path, dst_path)

    print(f"\nГотово! Шрифты скопированы в {OUTPUT_DIR}:")
    print(f"  train: {len(splits['train'])} шрифтов")
    print(f"  test:  {len(splits['test'])} шрифтов")


if __name__ == "__main__":
    main()
