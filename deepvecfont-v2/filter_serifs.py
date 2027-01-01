import csv
import shutil
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
SRC_ROOT = BASE_DIR / "data" / "font_ttfs" / "rus_all"
DST_ROOT = BASE_DIR / "data" / "font_ttfs" / "rus"
MANIFEST_PATH = SRC_ROOT / "manifest.csv"

INCLUDE_UNKNOWN = False  # Поставьте True, если захотите добавить 235 неклассифицированных шрифтов

def main():
    if not MANIFEST_PATH.exists():
        print(f"[ОШИБКА] Манифест не найден: {MANIFEST_PATH}")
        print("Проверьте, что вы перенесли исходные шрифты в data\\font_ttfs\\rus_all")
        return

    allowed_styles = {"serif", "unknown"} if INCLUDE_UNKNOWN else {"serif"}
    copied = {"train": 0, "test": 0}

    with open(MANIFEST_PATH, "r", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        print("Заголовки манифеста:", header)

        for row in reader:
            cells_lower = [c.strip().lower() for c in row]
            if not any(st in cells_lower for st in allowed_styles):
                continue

            # Ищем ячейку с именем файла .ttf или .otf
            fname = ""
            for cell in row:
                val = cell.strip()
                if val.lower().endswith((".ttf", ".otf")):
                    fname = Path(val).name
                    break

            if not fname:
                continue

            for split in ("train", "test"):
                src_file = SRC_ROOT / split / fname
                if src_file.exists():
                    dst_dir = DST_ROOT / split
                    dst_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_file, dst_dir / fname)
                    copied[split] += 1
                    break

    print(f"Готово! Скопировано антикв: train={copied['train']}, test={copied['test']}")

if __name__ == "__main__":
    main()
