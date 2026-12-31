import os
import glob
import numpy as np

DATA_DIR = os.path.join("data", "vecfont_dataset_", "rus")

def check_stats():
    print("--- 1. Проверка mean.npz и stdev.npz ---")
    for fname in ["mean.npz", "stdev.npz"]:
        fpath = os.path.join(DATA_DIR, fname)
        if not os.path.exists(fpath):
            print(f"[ОШИБКА] Не найден файл: {fpath}")
            continue
        arr = np.load(fpath)
        print(f"{fname}: shape={arr.shape}, min={arr.min():.6f}, max={arr.max():.6f}")
        if not np.isfinite(arr).all():
            print(f"[КРИТИЧНО] В {fname} есть NaN или Inf!")
        if fname == "stdev.npz" and (arr == 0).any():
            print(f"[КРИТИЧНО] В {fname} есть нули (деление на ноль при нормализации!): индексы {np.where(arr == 0)[0]}")

def check_folders():
    print("\n--- 2. Проверка папок шрифтов (train и test) ---")
    bad_folders = set()
    total_checked = 0

    for split in ["train", "test"]:
        split_dir = os.path.join(DATA_DIR, split)
        if not os.path.exists(split_dir):
            continue

        folders = sorted(os.listdir(split_dir))
        for folder in folders:
            folder_path = os.path.join(split_dir, folder)
            if not os.path.isdir(folder_path):
                continue
            total_checked += 1

            # Проверка всех .npy внутри папки шрифта
            for npy_path in glob.glob(os.path.join(folder_path, "*.npy")):
                arr = np.load(npy_path, allow_pickle=True)
                if arr.dtype.kind in ("f", "i", "u"):
                    if not np.isfinite(arr).all():
                        print(f"[NaN/Inf] {npy_path}")
                        bad_folders.add(folder_path)

            # Проверка пустых изображений (например, AdobeBlank)
            img_path = os.path.join(folder_path, "rendered_64.npy")
            if os.path.exists(img_path):
                imgs = np.load(img_path)
                if imgs.max() == imgs.min():
                    print(f"[Пустые картинки] {folder_path} (все пиксели одинаковые: {imgs.max()})")
                    bad_folders.add(folder_path)

            # Проверка нулевой длины последовательностей
            len_path = os.path.join(folder_path, "seq_len.npy")
            if os.path.exists(len_path):
                lens = np.load(len_path)
                if (lens <= 0).any():
                    print(f"[Нулевая длина контура] {folder_path}: {lens.flatten()}")
                    bad_folders.add(folder_path)

    print(f"\nИтого проверено папок шрифтов: {total_checked}")
    print(f"Найдено проблемных папок: {len(bad_folders)}")
    if bad_folders:
        print("Список на удаление:")
        for bf in sorted(bad_folders):
            print("  ", bf)

if __name__ == "__main__":
    check_stats()
    check_folders()
