#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Локальный CLI-скрипт восстановления и достройки латинских шрифтов (A-Z, a-z)
на базе DeepVecFont-v2 (CVPR 2023) и pure-Python fontTools (без FontForge).

Возможности:
  • Вход: файл шрифта (.ttf/.otf), папка с изображениями или одно изображение.
  • Автоматическое клонирование и патчинг репозитория yizhiwang96/deepvecfont-v2
    (однопоточность, отключение отбраковки дублей, совместимость с NumPy 2.x).
  • Полный отказ от FontForge: генерация SFD (SplineSet) и сборка финального
    .ttf / .otf выполняются целиком на fontTools (+ potrace для векторизации PNG).
  • Цифры, знаки препинания и прочие не-латинские символы сохраняются ТОЛЬКО
    если они уже присутствовали во входном шрифте (ничего лишнего не додумывается).
  • Автовыбор лучшего сэмпла из N вариантов для каждой сгенерированной буквы,
    контактный лист предпросмотра (candidates_preview.png) и мгновенная ручная
    пересборка через --pick / --selection / --repack-only без перезапуска нейросети.

Примеры запуска:
  # Из неполного шрифта (.ttf/.otf):
  python dvf2_font_restore_cli.py -i my_font.ttf -o restored.ttf --ckpt 600.ckpt

  # Из папки с картами/изображениями:
  python dvf2_font_restore_cli.py -i ./cards -o tarot_latin.ttf --ckpt 600.ckpt --search-mode bottom

  # Из одного изображения:
  python dvf2_font_restore_cli.py -i ./sheet.png -o sheet.otf --ckpt 600.ckpt --search-mode full

  # Ручная замена выбранных сэмплов после просмотра candidates_preview.png:
  python dvf2_font_restore_cli.py -i my_font.ttf -o restored.ttf --ckpt 600.ckpt \
      --work-dir ./dvf2_work --pick B=3,g=5,Q=1 --repack-only
"""

from __future__ import annotations

import argparse
import ast
import copy
import glob
import io
import json
import math
import os
import re
import shutil
import string
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# Константы
# ---------------------------------------------------------------------------

LATIN_UPPER = string.ascii_uppercase  # A-Z (id 0..25)
LATIN_LOWER = string.ascii_lowercase  # a-z (id 26..51)
ALL_LATIN = LATIN_UPPER + LATIN_LOWER  # 52 буквы

CYRILLIC_UPPER_66 = "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"  # 33
CYRILLIC_LOWER_66 = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"  # 33
CYRILLIC_UPPER_64 = "АБВГДЕЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"   # 32 (без Ё)
CYRILLIC_LOWER_64 = "абвгдежзийклмнопрстуфхцчшщъыьэюя"   # 32 (без ё)

LATIN_STYLE_GROUPS = [
    ["H", "E", "F", "L", "T", "I", "h", "e", "l", "t"],
    ["O", "C", "D", "G", "Q", "U", "o", "c", "d", "g"],
    ["A", "V", "N", "M", "W", "X", "a", "v", "n", "m"],
    ["S", "R", "P", "B", "J", "Z", "s", "r", "p", "b"],
]
CYRILLIC_STYLE_GROUPS = [
    ["Н", "П", "Е", "Г", "Т", "И", "н", "п", "е", "т"],
    ["О", "С", "Ю", "Ф", "Э", "о", "с", "ю", "ф", "э"],
    ["А", "М", "Л", "Ж", "Х", "а", "м", "л", "ж", "х"],
    ["В", "Р", "Б", "З", "Я", "в", "р", "б", "з", "я"],
]

CYRILLIC_BASE_REFS_8: Tuple[str, ...] = ("А", "В", "Н", "О", "а", "д", "к", "о")

CHAR_TO_ID = {ch: idx for idx, ch in enumerate(ALL_LATIN)}
ID_TO_CHAR = {idx: ch for idx, ch in enumerate(ALL_LATIN)}
ACTIVE_SCRIPT = "latin"
ACTIVE_ASCENDERS = set("bdfhklt")
ACTIVE_DESCENDERS = set("gjpqy")
ACTIVE_TALL_LOWER = set("i")
ACTIVE_STYLE_GROUPS = [list(g) for g in LATIN_STYLE_GROUPS]
ACTIVE_SPECIMEN_UPPER = "THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG"
ACTIVE_SPECIMEN_LOWER = "the quick brown fox jumps over the lazy dog"

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
FONT_EXTS = {".ttf", ".otf"}

DVF2_REPO_URL = "https://github.com/yizhiwang96/deepvecfont-v2.git"
DEFAULT_EXP_NAME = "dvf_base_exp_eng"
DEFAULT_MODEL_NAME = "main_model"
DEFAULT_MAX_SEQ_LEN = 51

CANVAS_SIZE = 128
OCR_PADDING = 16


def configure_active_charset(
    script_mode: str = "latin",
    ckpt_char_num: Optional[int] = None,
    charset_file: str = "",
) -> str:
    """
    Переключает активный алфавит (латиница 52, кириллица 66/64 или пользовательский --charset-file),
    синхронизируя глобальные словари и стилевые группы для всех этапов пайплайна.
    """
    global LATIN_UPPER, LATIN_LOWER, ALL_LATIN, CHAR_TO_ID, ID_TO_CHAR
    global ACTIVE_SCRIPT, ACTIVE_ASCENDERS, ACTIVE_DESCENDERS, ACTIVE_TALL_LOWER
    global ACTIVE_STYLE_GROUPS, ACTIVE_SPECIMEN_UPPER, ACTIVE_SPECIMEN_LOWER

    if charset_file:
        raw = open(charset_file, "r", encoding="utf-8").read().replace("\r", "").replace("\n", "")
        dedup = "".join(dict.fromkeys(c for c in raw if not c.isspace()))
        if len(dedup) < 4:
            raise ValueError(f"В --charset-file слишком мало символов ({len(dedup)}): {charset_file}")
        ALL_LATIN = dedup
        LATIN_UPPER = "".join(c for c in dedup if c.isupper()) or dedup
        LATIN_LOWER = "".join(c for c in dedup if c.islower())
        is_cyr = any("\u0400" <= c <= "\u04FF" for c in dedup)
        ACTIVE_SCRIPT = "cyrillic" if is_cyr else "custom"
    elif script_mode == "cyrillic":
        use_64 = ckpt_char_num == 64
        LATIN_UPPER = CYRILLIC_UPPER_64 if use_64 else CYRILLIC_UPPER_66
        LATIN_LOWER = CYRILLIC_LOWER_64 if use_64 else CYRILLIC_LOWER_66
        ALL_LATIN = LATIN_UPPER + LATIN_LOWER
        ACTIVE_SCRIPT = "cyrillic"
    else:
        LATIN_UPPER = string.ascii_uppercase
        LATIN_LOWER = string.ascii_lowercase
        ALL_LATIN = LATIN_UPPER + LATIN_LOWER
        ACTIVE_SCRIPT = "latin"

    CHAR_TO_ID = {ch: idx for idx, ch in enumerate(ALL_LATIN)}
    ID_TO_CHAR = {idx: ch for idx, ch in enumerate(ALL_LATIN)}

    if ACTIVE_SCRIPT == "cyrillic":
        ACTIVE_ASCENDERS = set("б")
        ACTIVE_DESCENDERS = set("друфцщ")
        ACTIVE_TALL_LOWER = set("йё")
        ACTIVE_STYLE_GROUPS = [list(g) for g in CYRILLIC_STYLE_GROUPS]
        ACTIVE_SPECIMEN_UPPER = "СЪЕШЬ ЖЕ ЕЩЁ ЭТИХ МЯГКИХ ФРАНЦУЗСКИХ БУЛОК"
        ACTIVE_SPECIMEN_LOWER = "съешь же ещё этих мягких французских булок"
    else:
        ACTIVE_ASCENDERS = set("bdfhklt")
        ACTIVE_DESCENDERS = set("gjpqy")
        ACTIVE_TALL_LOWER = set("i")
        ACTIVE_STYLE_GROUPS = [list(g) for g in LATIN_STYLE_GROUPS]
        ACTIVE_SPECIMEN_UPPER = "THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG"
        ACTIVE_SPECIMEN_LOWER = "the quick brown fox jumps over the lazy dog"

    return ACTIVE_SCRIPT


def active_dvf2_language() -> str:
    """Возвращает код языка DeepVecFont-v2 ('rus' для кириллицы, 'eng' иначе)."""
    return "rus" if ACTIVE_SCRIPT == "cyrillic" else "eng"


def _load_ui_font(size: int = 16):
    """Возвращает Unicode-шрифт (для корректной отрисовки кириллицы в превью) с fallback на default."""
    candidates = [
        "arial.ttf",
        "segoeui.ttf",
        "calibri.ttf",
        "tahoma.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\calibri.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ]
    for path_c in candidates:
        try:
            return ImageFont.truetype(path_c, size)
        except Exception:
            continue
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Вспомогательные функции ввода-вывода (Unicode-безопасные для Windows)
# ---------------------------------------------------------------------------

def log(msg: str) -> None:
    print(msg, flush=True)


def detect_source_type(path: str) -> str:
    """Определяет тип входного пути: folder | image | font | missing | unsupported."""
    p = os.path.abspath(path)
    if not os.path.exists(p):
        return "missing"
    if os.path.isdir(p):
        return "folder"
    if os.path.isfile(p):
        ext = os.path.splitext(p)[1].lower()
        if ext in FONT_EXTS:
            return "font"
        if ext in IMAGE_EXTS:
            return "image"
        return "unsupported"
    return "missing"


def read_image_unicode(path: str, flags: int = 1):
    """Безопасное чтение изображений через numpy.fromfile (работает с кириллицей на Windows)."""
    import cv2

    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def write_image_unicode(path: str, img: np.ndarray) -> bool:
    """Безопасная запись изображений (работает с кириллицей на Windows)."""
    import cv2

    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        return False
    buf.tofile(path)
    return True


def find_potrace(explicit_path: Optional[str] = None) -> str:
    """Находит исполняемый файл potrace в системе."""
    if explicit_path:
        if os.path.isfile(explicit_path):
            return os.path.abspath(explicit_path)
        raise FileNotFoundError(f"Указанный potrace не найден: {explicit_path}")

    found = shutil.which("potrace")
    if found:
        return found

    # Типичные пути установки на Windows / macOS
    candidates = [
        r"C:\Program Files\potrace\potrace.exe",
        r"C:\potrace\potrace.exe",
        r"C:\Tools\potrace\potrace.exe",
        "/opt/homebrew/bin/potrace",
        "/usr/local/bin/potrace",
        "/usr/bin/potrace",
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c

    raise FileNotFoundError(
        "Не найден бинарник 'potrace'. Установите его:\n"
        "  • Windows: скачайте с https://potrace.sourceforge.net/ и добавьте в PATH "
        "(или передайте --potrace путь\\к\\potrace.exe)\n"
        "  • macOS: brew install potrace\n"
        "  • Ubuntu/Debian: sudo apt-get install potrace"
    )


# ---------------------------------------------------------------------------
# Этап 1. Авто-клонирование и патчинг репозитория DeepVecFont-v2
# ---------------------------------------------------------------------------

def ensure_dvf2_repo(repo_dir: str, auto_clone: bool = True) -> str:
    """Проверяет наличие репозитория deepvecfont-v2, при необходимости клонирует и патчит."""
    repo_dir = os.path.abspath(repo_dir)
    test_script = os.path.join(repo_dir, "test_few_shot.py")

    if not os.path.isfile(test_script):
        if not auto_clone:
            raise FileNotFoundError(
                f"Репозиторий DeepVecFont-v2 не найден в {repo_dir} (отключён авто-клон --no-clone)."
            )
        if os.path.exists(repo_dir) and os.listdir(repo_dir):
            raise FileExistsError(
                f"Папка {repo_dir} существует и не пуста, но не содержит test_few_shot.py."
            )
        os.makedirs(os.path.dirname(repo_dir) or ".", exist_ok=True)
        log(f"[1/6] Клонирование DeepVecFont-v2 в {repo_dir} ...")
        cmd = ["git", "clone", "--depth", "1", DVF2_REPO_URL, repo_dir]
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if res.returncode != 0:
            raise RuntimeError(f"Ошибка git clone:\n{res.stderr or res.stdout}")
        log("      Репозиторий успешно клонирован.")
    else:
        log(f"[1/6] Используется репозиторий DeepVecFont-v2: {repo_dir}")

    patch_dvf2_repo(repo_dir)
    return repo_dir


def patch_dvf2_repo(repo_dir: str) -> None:
    """
    Применяет патчи совместимости (аналогично Ячейке 2 Colab + защита для Windows/NumPy 2.x):
      • Однопоточность в data_utils (избегает зависаний multiprocessing на Windows/Colab).
      • Отключение отбраковки дубликатов в write_data_to_dirs.py.
      • Замена удалённого np.int на int для NumPy 2.x.
      • Защита np.float / np.bool для новых версий NumPy (только в безопасных паттернах).
    """
    data_utils_dir = os.path.join(repo_dir, "data_utils")
    patches = {
        "convert_ttf_to_sfd.py": [("process_num = ", "process_num = 1")],
        "write_glyph_imgs.py": [("process_nums = ", "process_nums = 1")],
        "write_data_to_dirs.py": [
            ("num_processes = ", "num_processes = 1"),
            ("if (rendered[0] == rendered[1]).all() == True:", "if False:"),
            ("if (rendered[0] == rendered[1]).all():", "if False:"),
        ],
        "relax_rep.py": [("num_processes = ", "num_processes = 1")],
    }

    patched_files = 0
    for fname, rules in patches.items():
        fpath = os.path.join(data_utils_dir, fname)
        if not os.path.isfile(fpath):
            continue
        with open(fpath, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
        changed = False
        out_lines = []
        for line in lines:
            replaced = False
            stripped = line.strip()
            for prefix, new_val in rules:
                if stripped.startswith(prefix):
                    indent = line[: len(line) - len(line.lstrip())]
                    new_line = f"{indent}{new_val}\n"
                    if new_line != line:
                        changed = True
                    out_lines.append(new_line)
                    replaced = True
                    break
            if not replaced:
                out_lines.append(line)
        if changed:
            with open(fpath, "w", encoding="utf-8") as f:
                f.writelines(out_lines)
            patched_files += 1

    # Фикс устаревших алиасов NumPy 2.x (np.int, np.float, np.bool)
    np_patched = 0
    for py_file in glob.glob(os.path.join(repo_dir, "**", "*.py"), recursive=True):
        with open(py_file, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()
        new_content = (
            content.replace("np.int)", "int)")
            .replace("np.int,", "int,")
            .replace("dtype=np.int", "dtype=int")
            .replace("astype(np.int)", "astype(int)")
            .replace("astype(np.bool)", "astype(bool)")
            .replace("dtype=np.bool", "dtype=bool")
            .replace("dtype=np.float)", "dtype=float)")
            .replace("dtype=np.float,", "dtype=float,")
            .replace("astype(np.float)", "astype(float)")
        )
        if new_content != content:
            with open(py_file, "w", encoding="utf-8") as f:
                f.write(new_content)
            np_patched += 1

    if patched_files or np_patched:
        log(f"      Применены патчи (data_utils: {patched_files}, NumPy 2.x: {np_patched}).")

    # Фикс write_data_to_dirs.py: при num_processes=1 не нужен отдельный сервер mp.Manager() на Windows
    wdd_p = os.path.join(data_utils_dir, "write_data_to_dirs.py")
    if os.path.isfile(wdd_p):
        wt = open(wdd_p, "r", encoding="utf-8", errors="replace").read()
        new_wt = wt.replace("return_dict = manager.dict()", "return_dict = {}").replace(
            "manager = mp.Manager()", "manager = None"
        )
        if new_wt != wt:
            open(wdd_p, "w", encoding="utf-8").write(new_wt)

    # Фикс dataloader.py: на Windows os.walk возвращает '\', из-за чего root.count('/') ломает depth
    dl_p = os.path.join(repo_dir, "dataloader.py")
    if os.path.isfile(dl_p):
        dt = open(dl_p, "r", encoding="utf-8", errors="replace").read()
        new_dt = dt.replace(
            "depth = root.count('/') - self.dir_path.count('/')",
            "depth = root.replace('\\\\', '/').rstrip('/').count('/') - self.dir_path.replace('\\\\', '/').rstrip('/').count('/')",
        ).replace(
            "num_workers=batch_size",
            "num_workers=0",
        )
        if new_dt != dt:
            open(dl_p, "w", encoding="utf-8").write(new_dt)

    # Фикс models/util_funcs.py: безопасный fallback без системной Cairo DLL на Windows + защита cal_iou от /0
    uf_p = os.path.join(repo_dir, "models", "util_funcs.py")
    if os.path.isfile(uf_p):
        ut = open(uf_p, "r", encoding="utf-8", errors="replace").read()
        new_ut = ut
        if "import cairosvg\n" in new_ut and "try:\n    import cairosvg" not in new_ut:
            new_ut = new_ut.replace(
                "import cairosvg\n",
                "try:\n    import cairosvg\nexcept Exception:\n    cairosvg = None\n",
            )
        old_svg2img = (
            "def svg2img(path_svg, path_img, img_size):\n"
            "    cairosvg.svg2png(url=path_svg, write_to=path_img, output_width=img_size, output_height=img_size)\n"
            "    img_arr = trans2_white_bg(path_img)\n"
            "    return img_arr"
        )
        new_svg2img = (
            "def svg2img(path_svg, path_img, img_size):\n"
            "    if cairosvg is None:\n"
            "        arr = np.full((img_size, img_size, 3), 255, dtype=np.uint8)\n"
            "        Image.fromarray(arr).save(path_img)\n"
            "        return arr[:, :, 0]\n"
            "    cairosvg.svg2png(url=path_svg, write_to=path_img, output_width=img_size, output_height=img_size)\n"
            "    img_arr = trans2_white_bg(path_img)\n"
            "    return img_arr"
        )
        if old_svg2img in new_ut:
            new_ut = new_ut.replace(old_svg2img, new_svg2img)
        old_iou = "    iou = np.sum(mask_img1 * mask_img2) / (np.sum(mask_img1 + mask_img2))"
        new_iou = "    _denom = np.sum(mask_img1 + mask_img2)\n    iou = (np.sum(mask_img1 * mask_img2) / _denom) if _denom > 0 else 0.0"
        if old_iou in new_ut:
            new_ut = new_ut.replace(old_iou, new_iou)
        old_m1 = "    mask_img1 = img1 < (255 * 3 / 4)"
        new_m1 = "    if img1.ndim == 3:\n        img1 = img1[:, :, 0]\n    mask_img1 = img1 < (255 * 3 / 4)"
        if old_m1 in new_ut and "if img1.ndim == 3:" not in new_ut:
            new_ut = new_ut.replace(old_m1, new_m1)
        if new_ut != ut:
            open(uf_p, "w", encoding="utf-8").write(new_ut)

    # Фикс test_few_shot.py: CPU/CUDA-совместимость + поддержка DVF2_TARGET_CHAR_IDS (ускоренная перегенерация выбранных букв)
    tfs_p = os.path.join(repo_dir, "test_few_shot.py")
    if os.path.isfile(tfs_p):
        tt = open(tfs_p, "r", encoding="utf-8", errors="replace").read()
        new_tt = tt
        if "_dvf_device = torch.device" not in new_tt:
            new_tt = new_tt.replace(
                "    model_main.load_state_dict(torch.load(path_ckpt)['model'])\n    model_main.cuda()",
                "    _dvf_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n"
                "    if not torch.cuda.is_available():\n"
                "        torch.Tensor.cuda = lambda self, *a, **kw: self\n"
                "        torch.nn.Module.cuda = lambda self, *a, **kw: self\n"
                "    model_main.load_state_dict(torch.load(path_ckpt, map_location=_dvf_device)['model'])\n"
                "    model_main.to(_dvf_device)",
            ).replace(
                "            for key in test_data: test_data[key] = test_data[key].cuda()",
                "            for key in test_data: test_data[key] = test_data[key].to(_dvf_device)",
            )
        if "_dvf_tids_env" not in new_tt:
            new_tt = new_tt.replace(
                "            iou_max = np.zeros(opts.char_num)\n            idx_best_sample = np.zeros(opts.char_num)",
                "            _dvf_tids_env = os.environ.get('DVF2_TARGET_CHAR_IDS', '').strip()\n"
                "            _dvf_tids = [int(x) for x in _dvf_tids_env.split(',') if x.strip() != ''] if _dvf_tids_env else list(range(opts.char_num))\n"
                "            iou_max = np.zeros(opts.char_num)\n"
                "            idx_best_sample = np.zeros(opts.char_num)",
            ).replace(
                "                for char_idx in range(opts.char_num):\n"
                "                    img_gt = (1.0 - img_trg[char_idx,...]).data",
                "                for _pos_c, char_idx in enumerate(_dvf_tids):\n"
                "                    img_gt = (1.0 - img_trg[_pos_c,...]).data",
            ).replace(
                "                    img_sample = (1.0 - img_output[char_idx,...]).data",
                "                    img_sample = (1.0 - img_output[_pos_c,...]).data",
            ).replace(
                "                for i, one_seq in enumerate(svg_dec_out):\n"
                "                    syn_svg_outfile = os.path.join(os.path.join(dir_save, \"svgs_single\"), f\"syn_{i:02d}_{sample_idx}_wo_refine.svg\")",
                "                for _pos_s, one_seq in enumerate(svg_dec_out):\n"
                "                    i = _dvf_tids[_pos_s]\n"
                "                    syn_svg_outfile = os.path.join(os.path.join(dir_save, \"svgs_single\"), f\"syn_{i:02d}_{sample_idx}_wo_refine.svg\")",
            ).replace(
                "                for i, one_seq in enumerate(svg_dec_out):\n"
                "                    syn_svg_outfile = os.path.join(os.path.join(dir_save, \"svgs_single\"), f\"syn_{i:02d}_{sample_idx}_refined.svg\")",
                "                for _pos_s, one_seq in enumerate(svg_dec_out):\n"
                "                    i = _dvf_tids[_pos_s]\n"
                "                    syn_svg_outfile = os.path.join(os.path.join(dir_save, \"svgs_single\"), f\"syn_{i:02d}_{sample_idx}_refined.svg\")",
            ).replace(
                "            for i in range(opts.char_num):",
                "            for i in _dvf_tids:",
            ).replace(
                "            tgt_commands_onehot = F.one_hot(svg_target[:, :, :1].long(), 4).squeeze()",
                "            tgt_commands_onehot = F.one_hot(svg_target[:, :, :1].long(), 4).squeeze(2)",
            )
        if new_tt != tt:
            open(tfs_p, "w", encoding="utf-8").write(new_tt)

    # Фикс models/model_main.py: точечная генерация только запрошенных DVF2_TARGET_CHAR_IDS + безопасный squeeze(2) для batch=1
    mm_p = os.path.join(repo_dir, "models", "model_main.py")
    if os.path.isfile(mm_p):
        mt = open(mm_p, "r", encoding="utf-8", errors="replace").read()
        new_mt = mt
        if "import os\n" not in new_mt:
            new_mt = "import os\n" + new_mt
        new_mt = new_mt.replace(
            "commands1 = F.one_hot(sampled_svg[:,:,:1].long(), 4).squeeze().transpose(0, 1)",
            "commands1 = F.one_hot(sampled_svg[:,:,:1].long(), 4).squeeze(2).transpose(0, 1)",
        ).replace(
            "commands2 = F.one_hot(sampled_svg_parralel[:, :, :1].long(), 4).squeeze().transpose(0, 1)",
            "commands2 = F.one_hot(sampled_svg_parralel[:, :, :1].long(), 4).squeeze(2).transpose(0, 1)",
        ).replace(
            "trg_seqlen = trg_seqlen.squeeze()",
            "trg_seqlen = trg_seqlen.squeeze(-1)",
        )
        old_fetch = (
            "            ref_cls = torch.tensor(ref_ids).cuda().unsqueeze(0).expand(self.opts.char_num, -1)\n"
            "        \n"
            "        if mode in {'train', 'val'}:\n"
            "            trg_cls = torch.randint(0, self.opts.char_num, (input_image.size(0), 1)).cuda()\n"
            "        else:\n"
            "            trg_cls = torch.arange(0, self.opts.char_num).cuda()\n"
            "            trg_cls = trg_cls.view(self.opts.char_num, 1)\n"
            "            input_image = input_image.expand(self.opts.char_num, -1, -1, -1)\n"
            "            input_sequence = input_sequence.expand(self.opts.char_num, -1, -1, -1)\n"
            "            input_pts_aux = input_pts_aux.expand(self.opts.char_num, -1, -1, -1)\n"
            "            input_seqlen = input_seqlen.expand(self.opts.char_num, -1, -1)"
        )
        new_fetch = (
            "            _dvf_tids_env = os.environ.get('DVF2_TARGET_CHAR_IDS', '').strip()\n"
            "            _dvf_tids = [int(x) for x in _dvf_tids_env.split(',') if x.strip() != ''] if _dvf_tids_env else list(range(self.opts.char_num))\n"
            "            _n_trg = len(_dvf_tids)\n"
            "            ref_cls = torch.tensor(ref_ids, device=input_image.device).unsqueeze(0).expand(_n_trg, -1)\n"
            "        \n"
            "        if mode in {'train', 'val'}:\n"
            "            trg_cls = torch.randint(0, self.opts.char_num, (input_image.size(0), 1)).cuda()\n"
            "        else:\n"
            "            trg_cls = torch.tensor(_dvf_tids, device=input_image.device).view(_n_trg, 1)\n"
            "            input_image = input_image.expand(_n_trg, -1, -1, -1)\n"
            "            input_sequence = input_sequence.expand(_n_trg, -1, -1, -1)\n"
            "            input_pts_aux = input_pts_aux.expand(_n_trg, -1, -1, -1)\n"
            "            input_seqlen = input_seqlen.expand(_n_trg, -1, -1)"
        )
        if old_fetch in new_mt and "_dvf_tids_env" not in new_mt:
            new_mt = new_mt.replace(old_fetch, new_fetch)
        if new_mt != mt:
            open(mm_p, "w", encoding="utf-8").write(new_mt)

    # Фикс models/transformers.py:
    #   • squeeze() -> squeeze(2) / squeeze(1), чтобы при перегенерации 1 буквы (batch=1, t=0/1) не схлопывался batch dim
    #   • убираем pdb.set_trace() внутри attention(), чтобы ошибки не глотались без трейсбека в subprocess
    #   • nn.Embedding(52, 512) -> nn.Embedding(opts.char_num, 512) для поддержки будущих кириллических чекпоинтов
    tr_p = os.path.join(repo_dir, "models", "transformers.py")
    if os.path.isfile(tr_p):
        trt = open(tr_p, "r", encoding="utf-8", errors="replace").read()
        new_trt = trt
        new_trt = new_trt.replace(
            "src = self.command_embed(commands.long()).squeeze() + \\",
            "src = self.command_embed(commands.long()).squeeze(2) + \\",
        ).replace(
            "        tgt_mask = tgt_mask.squeeze()\n",
            "        tgt_mask = tgt_mask.squeeze(1)\n",
        ).replace(
            "        self.cls_embedding = nn.Embedding(52,512)",
            "        self.cls_embedding = nn.Embedding(opts.char_num, 512)",
        ).replace(
            "        except:\n            pdb.set_trace()",
            "        except Exception:\n            raise",
        )
        if new_trt != trt:
            open(tr_p, "w", encoding="utf-8").write(new_trt)


# ---------------------------------------------------------------------------
# Этап 2. Геометрия, парсер SVG и pure-Python растеризатор (без Cairo DLL)
# ---------------------------------------------------------------------------

def _eval_cubic(p0, p1, p2, p3, t: float):
    mt = 1.0 - t
    x = mt**3 * p0[0] + 3 * mt**2 * t * p1[0] + 3 * mt * t**2 * p2[0] + t**3 * p3[0]
    y = mt**3 * p0[1] + 3 * mt**2 * t * p1[1] + 3 * mt * t**2 * p2[1] + t**3 * p3[1]
    return (x, y)


def _eval_quad(p0, p1, p2, t: float):
    mt = 1.0 - t
    x = mt**2 * p0[0] + 2 * mt * t * p1[0] + t**2 * p2[0]
    y = mt**2 * p0[1] + 2 * mt * t * p1[1] + t**2 * p2[1]
    return (x, y)


def _quad_to_cubic(p0, p1, p2):
    """Точное повышение степени квадратичной кривой Безье до кубической."""
    c1 = (p0[0] + (2.0 / 3.0) * (p1[0] - p0[0]), p0[1] + (2.0 / 3.0) * (p1[1] - p0[1]))
    c2 = (p2[0] + (2.0 / 3.0) * (p1[0] - p2[0]), p2[1] + (2.0 / 3.0) * (p1[1] - p2[1]))
    return (c1, c2, p2)


def _arc_to_cubics(p0, rx, ry, x_rot_deg, large_arc, sweep, p1):
    """Конвертирует SVG-дугу (A/a) в список кубических сегментов (c1, c2, end)."""
    x1, y1 = p0
    x2, y2 = p1
    if math.hypot(x2 - x1, y2 - y1) < 1e-9:
        return []
    rx, ry = abs(rx), abs(ry)
    if rx < 1e-9 or ry < 1e-9:
        return [(p0, p1, p1)]

    phi = math.radians(x_rot_deg % 360.0)
    cos_p, sin_p = math.cos(phi), math.sin(phi)
    dx2, dy2 = (x1 - x2) / 2.0, (y1 - y2) / 2.0
    x1p = cos_p * dx2 + sin_p * dy2
    y1p = -sin_p * dx2 + cos_p * dy2

    lam = (x1p**2) / (rx**2) + (y1p**2) / (ry**2)
    if lam > 1.0:
        s = math.sqrt(lam)
        rx *= s
        ry *= s

    rx2, ry2 = rx**2, ry**2
    x1p2, y1p2 = x1p**2, y1p**2
    num = max(0.0, rx2 * ry2 - rx2 * y1p2 - ry2 * x1p2)
    den = rx2 * y1p2 + ry2 * x1p2
    factor = math.sqrt(num / den) if den > 1e-12 else 0.0
    if bool(large_arc) == bool(sweep):
        factor = -factor

    cxp = factor * (rx * y1p / ry)
    cyp = factor * (-ry * x1p / rx)
    cx = cos_p * cxp - sin_p * cyp + (x1 + x2) / 2.0
    cy = sin_p * cxp + cos_p * cyp + (y1 + y2) / 2.0

    def angle(ux, uy, vx, vy):
        dot = ux * vx + uy * vy
        n = math.hypot(ux, uy) * math.hypot(vx, vy)
        if n < 1e-12:
            return 0.0
        a = math.acos(max(-1.0, min(1.0, dot / n)))
        return -a if (ux * vy - uy * vx) < 0 else a

    ux, uy = (x1p - cxp) / rx, (y1p - cyp) / ry
    vx, vy = (-x1p - cxp) / rx, (-y1p - cyp) / ry
    theta1 = angle(1.0, 0.0, ux, uy)
    dtheta = angle(ux, uy, vx, vy)
    if not sweep and dtheta > 0:
        dtheta -= 2.0 * math.pi
    elif sweep and dtheta < 0:
        dtheta += 2.0 * math.pi

    n_segs = max(1, int(math.ceil(abs(dtheta) / (math.pi / 2.0))))
    dt = dtheta / n_segs
    segs = []
    for i in range(n_segs):
        t1 = theta1 + i * dt
        t2 = t1 + dt
        alpha = (4.0 / 3.0) * math.tan(dt / 4.0)
        cos1, sin1 = math.cos(t1), math.sin(t1)
        cos2, sin2 = math.cos(t2), math.sin(t2)

        def to_world(lx, ly):
            return (
                cx + rx * (cos_p * lx - sin_p * ly),
                cy + ry * (sin_p * lx + cos_p * ly),
            )

        q1 = to_world(cos1 - alpha * sin1, sin1 + alpha * cos1)
        q2 = to_world(cos2 + alpha * sin2, sin2 - alpha * cos2)
        q3 = to_world(cos2, sin2)
        segs.append((q1, q2, q3))
    return segs


_TOKEN_RE = re.compile(r"[MmZzLlHhVvCcSsQqTtAa]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _parse_svg_transform(transform_str: str):
    """Возвращает 2D аффинную матрицу (a, b, c, d, e, f) для SVG transform."""
    a, b, c, d, e, f = 1.0, 0.0, 0.0, 1.0, 0.0, 0.0
    if not transform_str:
        return (a, b, c, d, e, f)

    def mul(m1, m2):
        a1, b1, c1, d1, e1, f1 = m1
        a2, b2, c2, d2, e2, f2 = m2
        return (
            a1 * a2 + c1 * b2,
            b1 * a2 + d1 * b2,
            a1 * c2 + c1 * d2,
            b1 * c2 + d1 * d2,
            a1 * e2 + c1 * f2 + e1,
            b1 * e2 + d1 * f2 + f1,
        )

    mat = (a, b, c, d, e, f)
    for fn, args_str in re.findall(r"(matrix|translate|scale|rotate)\s*\(([^)]*)\)", transform_str):
        vals = [float(v) for v in re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", args_str)]
        if fn == "matrix" and len(vals) >= 6:
            m = tuple(vals[:6])
        elif fn == "translate":
            tx = vals[0] if vals else 0.0
            ty = vals[1] if len(vals) > 1 else 0.0
            m = (1.0, 0.0, 0.0, 1.0, tx, ty)
        elif fn == "scale":
            sx = vals[0] if vals else 1.0
            sy = vals[1] if len(vals) > 1 else sx
            m = (sx, 0.0, 0.0, sy, 0.0, 0.0)
        elif fn == "rotate" and vals:
            rad = math.radians(vals[0])
            cs, sn = math.cos(rad), math.sin(rad)
            if len(vals) >= 3:
                cx, cy = vals[1], vals[2]
                m = mul(mul((1, 0, 0, 1, cx, cy), (cs, sn, -sn, cs, 0, 0)), (1, 0, 0, 1, -cx, -cy))
            else:
                m = (cs, sn, -sn, cs, 0.0, 0.0)
        else:
            continue
        mat = mul(mat, m)
    return mat


def _apply_affine(pt, mat):
    a, b, c, d, e, f = mat
    x, y = pt
    return (a * x + c * y + e, b * x + d * y + f)


def _sanitize_svg_text(raw: str) -> str:
    """
    Очищает SVG от распространённого бага DeepVecFont-v2 (junk after document element):
    склеенных друг за другом документов <svg>...</svg><svg>...</svg> или мусора после </svg>.
    Если исходный XML уже валиден, возвращает его без изменений.
    """
    import xml.etree.ElementTree as ET

    text = (raw or "").lstrip("\ufeff").strip()
    if not text:
        return text
    try:
        ET.fromstring(text)
        return text
    except ET.ParseError:
        pass

    blocks = re.findall(r"<svg\b[^>]*>.*?</svg>", text, flags=re.IGNORECASE | re.DOTALL)
    # При склейке нескольких <svg> (например, дозапись в *_wo_refine.svg) берём последний валидный блок
    for blk in reversed(blocks):
        try:
            ET.fromstring(blk)
            return blk
        except ET.ParseError:
            continue

    # Запасной вариант: обрезаем хвост после первого </svg> или оборачиваем голый текст до закрытия
    end_idx = text.lower().find("</svg>")
    if end_idx != -1:
        start_idx = text.lower().find("<svg")
        if start_idx != -1 and start_idx < end_idx:
            return text[start_idx : end_idx + len("</svg>")]
    return text


def _read_clean_svg_text(svg_path: str) -> str:
    raw = open(svg_path, "r", encoding="utf-8", errors="ignore").read()
    return _sanitize_svg_text(raw)


def parse_svg_contours(svg_path: str) -> Tuple[List[List[Tuple]], Tuple[float, float, float, float]]:
    """
    Парсит SVG в список замкнутых контуров из команд:
      ('M', (x, y))
      ('L', (x, y))
      ('C', (c1x, c1y), (c2x, c2y), (x, y))
      ('Z',)
    Также возвращает viewBox (min_x, min_y, width, height).
    Работает со всеми форматами: DeepVecFont-v2 SVG, potrace SVG (с <g transform=...>).
    """
    import xml.etree.ElementTree as ET

    clean_xml = _read_clean_svg_text(svg_path)
    root = ET.fromstring(clean_xml)

    vb_str = root.attrib.get("viewBox") or root.attrib.get("viewbox")
    if vb_str:
        nums = [float(x) for x in re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", vb_str)]
        viewbox = (nums[0], nums[1], nums[2], nums[3]) if len(nums) >= 4 else (0.0, 0.0, 128.0, 128.0)
    else:
        def _dim(val, default=128.0):
            if not val:
                return default
            m = re.search(r"[-+]?(?:\d+\.?\d*|\.\d+)", val)
            return float(m.group(0)) if m else default
        viewbox = (0.0, 0.0, _dim(root.attrib.get("width")), _dim(root.attrib.get("height")))

    def compose(m1, m2):
        a1, b1, c1, d1, e1, f1 = m1
        a2, b2, c2, d2, e2, f2 = m2
        return (
            a1 * a2 + c1 * b2,
            b1 * a2 + d1 * b2,
            a1 * c2 + c1 * d2,
            b1 * c2 + d1 * d2,
            a1 * e2 + c1 * f2 + e1,
            b1 * e2 + d1 * f2 + f1,
        )

    def _is_white_fill(elem) -> bool:
        fill = (elem.attrib.get("fill") or "").strip().lower()
        style = (elem.attrib.get("style") or "").lower()
        if "fill:" in style:
            m = re.search(r"fill\s*:\s*([^;]+)", style)
            if m:
                fill = m.group(1).strip()
        if fill in {"none", "white", "#fff", "#ffffff", "rgb(255,255,255)", "rgb(255, 255, 255)"}:
            return True
        return False

    contours: List[List[Tuple]] = []

    def walk(elem, parent_mat):
        tag = elem.tag.split("}")[-1].lower()
        local_mat = _parse_svg_transform(elem.attrib.get("transform", ""))
        cur_mat = compose(parent_mat, local_mat)

        if tag == "path":
            if _is_white_fill(elem):
                return
            d_str = elem.attrib.get("d", "")
            if d_str.strip():
                contours.extend(_parse_path_d(d_str, cur_mat))
        elif tag in {"polygon", "polyline"} and not _is_white_fill(elem):
            pts_raw = [float(x) for x in re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", elem.attrib.get("points", ""))]
            if len(pts_raw) >= 4:
                ops = [("M", _apply_affine((pts_raw[0], pts_raw[1]), cur_mat))]
                for i in range(2, len(pts_raw) - 1, 2):
                    ops.append(("L", _apply_affine((pts_raw[i], pts_raw[i + 1]), cur_mat)))
                ops.append(("Z",))
                contours.append(ops)
        elif tag == "rect" and not _is_white_fill(elem):
            x = float(elem.attrib.get("x", 0.0))
            y = float(elem.attrib.get("y", 0.0))
            w = float(elem.attrib.get("width", 0.0))
            h = float(elem.attrib.get("height", 0.0))
            # Пропускаем белый/фоновый прямоугольник на весь холст
            if w > 0 and h > 0 and not (w >= viewbox[2] * 0.96 and h >= viewbox[3] * 0.96):
                p0 = _apply_affine((x, y), cur_mat)
                p1 = _apply_affine((x + w, y), cur_mat)
                p2 = _apply_affine((x + w, y + h), cur_mat)
                p3 = _apply_affine((x, y + h), cur_mat)
                contours.append([("M", p0), ("L", p1), ("L", p2), ("L", p3), ("Z",)])
        else:
            for child in elem:
                walk(child, cur_mat)

    walk(root, (1.0, 0.0, 0.0, 1.0, 0.0, 0.0))
    return contours, viewbox


def _parse_path_d(d_str: str, mat) -> List[List[Tuple]]:
    tokens = _TOKEN_RE.findall(d_str)
    i = 0
    cmd = None
    cur = (0.0, 0.0)
    start = (0.0, 0.0)
    last_ctrl = None
    last_cmd = None
    contours: List[List[Tuple]] = []
    cur_ops: List[Tuple] = []

    def is_cmd(tok: str) -> bool:
        return len(tok) == 1 and tok.isalpha()

    def finish_contour(close: bool):
        nonlocal cur_ops
        if len(cur_ops) >= 2:
            if close and (not cur_ops or cur_ops[-1][0] != "Z"):
                cur_ops.append(("Z",))
            elif not close and cur_ops[-1][0] != "Z":
                cur_ops.append(("Z",))
            contours.append(cur_ops)
        cur_ops = []

    n = len(tokens)
    while i < n:
        if is_cmd(tokens[i]):
            cmd = tokens[i]
            i += 1
        elif cmd is None:
            i += 1
            continue

        if cmd in ("M", "m"):
            if i + 2 > n:
                break
            if cur_ops:
                finish_contour(False)
            x, y = float(tokens[i]), float(tokens[i + 1])
            i += 2
            if cmd == "m":
                x += cur[0]
                y += cur[1]
            cur = start = (x, y)
            cur_ops.append(("M", _apply_affine(cur, mat)))
            last_ctrl = None
            last_cmd = cmd
            cmd = "L" if cmd == "M" else "l"

        elif cmd in ("L", "l"):
            if i + 2 > n:
                break
            x, y = float(tokens[i]), float(tokens[i + 1])
            i += 2
            if cmd == "l":
                x += cur[0]
                y += cur[1]
            cur = (x, y)
            cur_ops.append(("L", _apply_affine(cur, mat)))
            last_ctrl = None
            last_cmd = cmd

        elif cmd in ("H", "h"):
            if i + 1 > n:
                break
            x = float(tokens[i])
            i += 1
            if cmd == "h":
                x += cur[0]
            cur = (x, cur[1])
            cur_ops.append(("L", _apply_affine(cur, mat)))
            last_ctrl = None
            last_cmd = cmd

        elif cmd in ("V", "v"):
            if i + 1 > n:
                break
            y = float(tokens[i])
            i += 1
            if cmd == "v":
                y += cur[1]
            cur = (cur[0], y)
            cur_ops.append(("L", _apply_affine(cur, mat)))
            last_ctrl = None
            last_cmd = cmd

        elif cmd in ("C", "c"):
            if i + 6 > n:
                break
            x1, y1, x2, y2, x, y = (float(tokens[i + k]) for k in range(6))
            i += 6
            if cmd == "c":
                x1 += cur[0]; y1 += cur[1]
                x2 += cur[0]; y2 += cur[1]
                x += cur[0]; y += cur[1]
            cur_ops.append(("C", _apply_affine((x1, y1), mat), _apply_affine((x2, y2), mat), _apply_affine((x, y), mat)))
            last_ctrl = (x2, y2)
            cur = (x, y)
            last_cmd = cmd

        elif cmd in ("S", "s"):
            if i + 4 > n:
                break
            x2, y2, x, y = (float(tokens[i + k]) for k in range(4))
            i += 4
            if cmd == "s":
                x2 += cur[0]; y2 += cur[1]
                x += cur[0]; y += cur[1]
            if last_cmd in ("C", "c", "S", "s") and last_ctrl is not None:
                x1 = 2 * cur[0] - last_ctrl[0]
                y1 = 2 * cur[1] - last_ctrl[1]
            else:
                x1, y1 = cur
            cur_ops.append(("C", _apply_affine((x1, y1), mat), _apply_affine((x2, y2), mat), _apply_affine((x, y), mat)))
            last_ctrl = (x2, y2)
            cur = (x, y)
            last_cmd = cmd

        elif cmd in ("Q", "q"):
            if i + 4 > n:
                break
            qx, qy, x, y = (float(tokens[i + k]) for k in range(4))
            i += 4
            if cmd == "q":
                qx += cur[0]; qy += cur[1]
                x += cur[0]; y += cur[1]
            c1, c2, end = _quad_to_cubic(cur, (qx, qy), (x, y))
            cur_ops.append(("C", _apply_affine(c1, mat), _apply_affine(c2, mat), _apply_affine(end, mat)))
            last_ctrl = (qx, qy)
            cur = (x, y)
            last_cmd = cmd

        elif cmd in ("T", "t"):
            if i + 2 > n:
                break
            x, y = float(tokens[i]), float(tokens[i + 1])
            i += 2
            if cmd == "t":
                x += cur[0]; y += cur[1]
            if last_cmd in ("Q", "q", "T", "t") and last_ctrl is not None:
                qx = 2 * cur[0] - last_ctrl[0]
                qy = 2 * cur[1] - last_ctrl[1]
            else:
                qx, qy = cur
            c1, c2, end = _quad_to_cubic(cur, (qx, qy), (x, y))
            cur_ops.append(("C", _apply_affine(c1, mat), _apply_affine(c2, mat), _apply_affine(end, mat)))
            last_ctrl = (qx, qy)
            cur = (x, y)
            last_cmd = cmd

        elif cmd in ("A", "a"):
            if i + 7 > n:
                break
            rx, ry, rot = float(tokens[i]), float(tokens[i + 1]), float(tokens[i + 2])
            large = int(float(tokens[i + 3]))
            sweep = int(float(tokens[i + 4]))
            x, y = float(tokens[i + 5]), float(tokens[i + 6])
            i += 7
            if cmd == "a":
                x += cur[0]; y += cur[1]
            for c1, c2, end in _arc_to_cubics(cur, rx, ry, rot, large, sweep, (x, y)):
                cur_ops.append(("C", _apply_affine(c1, mat), _apply_affine(c2, mat), _apply_affine(end, mat)))
            cur = (x, y)
            last_ctrl = None
            last_cmd = cmd

        elif cmd in ("Z", "z"):
            finish_contour(True)
            cur = start
            last_ctrl = None
            last_cmd = cmd
            cmd = None
        else:
            i += 1

    if cur_ops:
        finish_contour(False)
    return contours


def flatten_contour(ops: Sequence[Tuple], steps: int = 12) -> List[Tuple[float, float]]:
    """Дискретизирует один контур в полигон (список точек)."""
    pts: List[Tuple[float, float]] = []
    cur = None
    for op in ops:
        k = op[0]
        if k == "M":
            cur = op[1]
            pts.append(cur)
        elif k == "L":
            cur = op[1]
            pts.append(cur)
        elif k == "C" and cur is not None:
            p0, p1, p2, p3 = cur, op[1], op[2], op[3]
            for s in range(1, steps + 1):
                pts.append(_eval_cubic(p0, p1, p2, p3, s / steps))
            cur = p3
    return pts


def signed_area(pts: Sequence[Tuple[float, float]]) -> float:
    n = len(pts)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return 0.5 * s


def point_in_poly(pt: Tuple[float, float], poly: Sequence[Tuple[float, float]]) -> bool:
    x, y = pt
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if ((y1 > y) != (y2 > y)) and (x < (x2 - x1) * (y - y1) / ((y2 - y1) + 1e-12) + x1):
            inside = not inside
    return inside


def reverse_contour(ops: Sequence[Tuple]) -> List[Tuple]:
    """Разворачивает направление обхода замкнутого контура."""
    cmds = [op for op in ops if op[0] in ("M", "L", "C")]
    if not cmds or cmds[0][0] != "M":
        return list(ops)
    start_pt = cmds[0][1]
    segs = []
    cur = start_pt
    for op in cmds[1:]:
        if op[0] == "L":
            segs.append(("L", cur, op[1]))
            cur = op[1]
        elif op[0] == "C":
            segs.append(("C", cur, op[1], op[2], op[3]))
            cur = op[3]
    if not segs:
        return list(ops)
    out: List[Tuple] = [("M", cur)]
    for seg in reversed(segs):
        if seg[0] == "L":
            out.append(("L", seg[1]))
        else:
            out.append(("C", seg[3], seg[2], seg[1]))
    out.append(("Z",))
    return out


def normalize_winding(contours: List[List[Tuple]], outer_ccw: bool = True) -> List[List[Tuple]]:
    """
    Нормализует направление обхода вложенных контуров (правило even-odd по глубине):
      • Для CFF (.otf): внешний контур CCW (signed_area > 0), дырки CW (< 0).
      • Для TrueType (.ttf): внешний контур CW (< 0), дырки CCW (> 0).
    """
    polys = [flatten_contour(c, steps=10) for c in contours]
    valid = []
    for c, p in zip(contours, polys):
        if len(p) >= 3 and abs(signed_area(p)) > 1e-3:
            valid.append((c, p))
    if not valid:
        return []

    out = []
    for idx, (c, p) in enumerate(valid):
        # Берём самую первую вершину — надёжнее центроида для вогнутых букв (C, G, S)
        test_pt = p[0]
        depth = 0
        area_i = abs(signed_area(p))
        for jdx, (_, pj) in enumerate(valid):
            if idx == jdx:
                continue
            if abs(signed_area(pj)) <= area_i:
                continue
            if point_in_poly(test_pt, pj):
                depth += 1
        want_ccw = outer_ccw if (depth % 2 == 0) else (not outer_ccw)
        cur_area = signed_area(p)
        if (want_ccw and cur_area < 0) or (not want_ccw and cur_area > 0):
            out.append(reverse_contour(c))
        else:
            out.append(c)
    return out


def _scanline_fill_polys(
    polys: Sequence[Sequence[Tuple[float, float]]],
    width: int,
    height: int,
    fill_rule: str = "nonzero",
) -> np.ndarray:
    """
    Точный pure-NumPy сканлайн-растеризатор с поддержкой nonzero и evenodd.
    Использует полуоткрытые интервалы [ymin, ymax) на центрах пикселей (y + 0.5, x + 0.5),
    поэтому самопересечения и перекрывающиеся контуры при nonzero остаются сплошными,
    а вложенные контуры противоположного обхода (O, A, B, e, g) остаются белыми.
    Возвращает bool-маску формы (height, width).
    """
    delta = np.zeros((height, width + 1), dtype=np.int32)
    use_nonzero = fill_rule != "evenodd"

    for poly in polys:
        m = len(poly)
        if m < 3:
            continue
        for i in range(m):
            x1, y1 = poly[i]
            x2, y2 = poly[(i + 1) % m]
            if not (math.isfinite(x1) and math.isfinite(y1) and math.isfinite(x2) and math.isfinite(y2)):
                continue
            if y1 == y2:
                continue
            if y2 > y1:
                ymin, ymax = y1, y2
                w = 1
            else:
                ymin, ymax = y2, y1
                w = -1
            r0 = max(0, int(math.ceil(ymin - 0.5)))
            r1 = min(height - 1, int(math.ceil(ymax - 0.5)) - 1)
            if r0 > r1:
                continue
            rows = np.arange(r0, r1 + 1, dtype=np.int32)
            ys = rows.astype(np.float64) + 0.5
            # Защита от микропогрешности float на границе полуоткрытого интервала
            valid = (ys >= ymin) & (ys < ymax)
            if not np.any(valid):
                continue
            rows = rows[valid]
            ys = ys[valid]
            x_int = x1 + (ys - y1) * ((x2 - x1) / (y2 - y1))
            cols = np.ceil(x_int - 0.5).astype(np.int32)
            keep = cols < width
            if not np.any(keep):
                continue
            rows = rows[keep]
            cols = np.maximum(0, cols[keep])
            np.add.at(delta, (rows, cols), w if use_nonzero else 1)

    winding = np.cumsum(delta[:, :width], axis=1)
    if use_nonzero:
        return winding != 0
    return (winding & 1) != 0


def _fit_gray_to_canvas(gray: np.ndarray, size: int, pad_frac: float = 0.12) -> np.ndarray:
    """Масштабирует непустое содержимое grayscale-изображения по bbox с отступами, сохраняя пропорции."""
    ink = gray < 250
    if not np.any(ink):
        return np.full((size, size), 255, dtype=np.uint8)
    ys, xs = np.where(ink)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = gray[y0:y1, x0:x1]
    ch, cw = crop.shape
    if ch <= 0 or cw <= 0:
        return np.full((size, size), 255, dtype=np.uint8)
    avail = max(1, int(round(size * (1.0 - 2.0 * pad_frac))))
    scale = avail / float(max(cw, ch))
    nw = max(1, int(round(cw * scale)))
    nh = max(1, int(round(ch * scale)))
    resized = Image.fromarray(crop, mode="L").resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("L", (size, size), 255)
    canvas.paste(resized, ((size - nw) // 2, (size - nh) // 2))
    return np.asarray(canvas, dtype=np.uint8)


def rasterize_contours(
    contours: Sequence[List[Tuple]],
    viewbox: Tuple[float, float, float, float],
    size: int = 128,
    fill_rule: str = "nonzero",
    auto_fit: bool = False,
    pad_frac: float = 0.12,
    supersample: int = 2,
) -> np.ndarray:
    """
    Pure-NumPy растеризатор SVG-контуров (не требует Cairo/GTK DLL на Windows).
    Поддерживает nonzero (стандарт SVG/DeepVecFont-v2) и evenodd, с 2× суперсэмплингом.
    Возвращает uint8-изображение (size x size): 255 = белый фон, 0 = чёрная краска.
    """
    raw_polys: List[List[Tuple[float, float]]] = []
    xs: List[float] = []
    ys: List[float] = []
    for c in contours:
        pts = [(float(x), float(y)) for x, y in flatten_contour(c, steps=20) if math.isfinite(x) and math.isfinite(y)]
        if len(pts) >= 3:
            raw_polys.append(pts)
            for px, py in pts:
                xs.append(px)
                ys.append(py)

    if not raw_polys or not xs:
        return np.full((size, size), 255, dtype=np.uint8)

    ss_mult = max(1, int(supersample))
    ss = size * ss_mult

    if auto_fit:
        x0, x1 = min(xs), max(xs)
        y0, y1 = min(ys), max(ys)
        bw = max(x1 - x0, 1e-6)
        bh = max(y1 - y0, 1e-6)
        avail = max(1.0, ss * (1.0 - 2.0 * max(0.0, min(0.4, pad_frac))))
        scale = avail / max(bw, bh)
        ox = (ss - bw * scale) * 0.5 - x0 * scale
        oy = (ss - bh * scale) * 0.5 - y0 * scale
    else:
        vx, vy, vw, vh = viewbox
        vw = max(vw, 1e-6)
        vh = max(vh, 1e-6)
        scale = (ss - 4.0 * ss_mult) / max(vw, vh)
        ox = (ss - vw * scale) * 0.5 - vx * scale
        oy = (ss - vh * scale) * 0.5 - vy * scale

    polys = [[(x * scale + ox, y * scale + oy) for x, y in pts] for pts in raw_polys]
    mask = _scanline_fill_polys(polys, ss, ss, fill_rule=fill_rule)
    img_ss = np.where(mask, 0, 255).astype(np.uint8)
    if ss_mult > 1:
        return np.asarray(Image.fromarray(img_ss, mode="L").resize((size, size), Image.Resampling.LANCZOS), dtype=np.uint8)
    return img_ss


def render_svg_to_gray(
    svg_path: str,
    size: int = 128,
    fill_rule: str = "nonzero",
    auto_fit: bool = False,
) -> np.ndarray:
    """Рендерит SVG в grayscale (255=фон, 0=штрих). Использует cairosvg если установлен, иначе pure-NumPy сканлайн."""
    try:
        import cairosvg  # type: ignore

        raw = _read_clean_svg_text(svg_path)
        rule = "evenodd" if fill_rule == "evenodd" else "nonzero"
        if "fill-rule=" in raw:
            raw = re.sub(r'fill-rule="[^"]*"', f'fill-rule="{rule}"', raw)
        else:
            raw = raw.replace("<path ", f'<path fill-rule="{rule}" ')
        render_sz = size * 2 if auto_fit else size
        png_bytes = cairosvg.svg2png(bytestring=raw.encode("utf-8"), output_width=render_sz, output_height=render_sz, background_color="white")
        img = Image.open(io.BytesIO(png_bytes)).convert("L")
        arr = np.asarray(img, dtype=np.uint8)
        if auto_fit:
            return _fit_gray_to_canvas(arr, size=size, pad_frac=0.12)
        return arr
    except Exception:
        contours, vb = parse_svg_contours(svg_path)
        return rasterize_contours(contours, vb, size=size, fill_rule=fill_rule, auto_fit=auto_fit)


def contours_bbox(contours: Sequence[List[Tuple]]) -> Optional[Tuple[float, float, float, float]]:
    xs, ys = [], []
    for c in contours:
        for x, y in flatten_contour(c, steps=10):
            xs.append(x)
            ys.append(y)
    if not xs:
        return None
    return (min(xs), min(ys), max(xs), max(ys))


def _is_finite_pt(pt) -> bool:
    return (
        isinstance(pt, (tuple, list))
        and len(pt) >= 2
        and math.isfinite(float(pt[0]))
        and math.isfinite(float(pt[1]))
    )


def draw_contours_to_pen(contours: Sequence[List[Tuple]], pen) -> None:
    """Передаёт список контуров ('M','L','C','Z') в любой fontTools Pen с защитой от NaN/Inf."""
    for c in contours:
        opened = False
        for op in c:
            k = op[0]
            if k == "M" and _is_finite_pt(op[1]):
                if opened:
                    pen.closePath()
                pen.moveTo((float(op[1][0]), float(op[1][1])))
                opened = True
            elif k == "L" and opened and _is_finite_pt(op[1]):
                pen.lineTo((float(op[1][0]), float(op[1][1])))
            elif k == "C" and opened and _is_finite_pt(op[1]) and _is_finite_pt(op[2]) and _is_finite_pt(op[3]):
                pen.curveTo(
                    (float(op[1][0]), float(op[1][1])),
                    (float(op[2][0]), float(op[2][1])),
                    (float(op[3][0]), float(op[3][1])),
                )
            elif k == "Z" and opened:
                pen.closePath()
                opened = False
        if opened:
            pen.closePath()


# ---------------------------------------------------------------------------
# Этап 3. Извлечение глифов из картинок (EasyOCR + OpenCV) или шрифта (fontTools)
# ---------------------------------------------------------------------------

def get_roi(img: np.ndarray, mode: str) -> np.ndarray:
    h, w = img.shape[:2]
    if mode == "bottom":
        return img[int(h * 0.80) : h, 0:w]
    if mode == "top":
        return img[0 : int(h * 0.25), 0:w]
    if mode == "center":
        return img[int(h * 0.25) : int(h * 0.75), int(w * 0.10) : int(w * 0.90)]
    return img


def clean_and_center_glyph(crop_gray: np.ndarray, component_mask: np.ndarray) -> Optional[np.ndarray]:
    import cv2

    h, w = crop_gray.shape
    scale = max(1, int(200 / max(h, w)))
    if scale > 1:
        crop_gray = cv2.resize(crop_gray, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)
        component_mask = cv2.resize(component_mask, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)

    _, binary = cv2.threshold(cv2.GaussianBlur(crop_gray, (3, 3), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    border = np.concatenate([binary[0, :], binary[-1, :], binary[:, 0], binary[:, -1]])
    if np.mean(border) < 127:
        binary = cv2.bitwise_not(binary)

    isolated = np.full_like(binary, 255)
    isolated[component_mask > 0] = binary[component_mask > 0]

    coords = cv2.findNonZero(cv2.bitwise_not(isolated))
    if coords is None:
        return None
    x, y, bw, bh = cv2.boundingRect(coords)
    glyph = isolated[y : y + bh, x : x + bw]

    target_size = CANVAS_SIZE - 2 * OCR_PADDING
    ratio = target_size / max(bw, bh)
    new_w, new_h = max(1, int(bw * ratio)), max(1, int(bh * ratio))
    resized = cv2.resize(glyph, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.full((CANVAS_SIZE, CANVAS_SIZE), 255, dtype=np.uint8)
    y0 = (CANVAS_SIZE - new_h) // 2
    x0 = (CANVAS_SIZE - new_w) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas


def _select_symbol_boxes(stats, bh: int, bw: int, target_len: int):
    """Отбирает связные компоненты букв внутри вырезанного текстового блока с отсевом пыли."""
    num_labels = stats.shape[0]

    def collect(allow_edge: bool, max_h_ratio: float = 0.96):
        boxes = []
        for i in range(1, num_labels):
            lx, ly, lw, lh, area = stats[i]
            aspect = lw / float(max(lh, 1))
            if (bh * 0.38 <= lh <= bh * max_h_ratio) and (0.12 <= aspect <= 1.65) and (area >= 20):
                if allow_edge or (lx > 0 and (lx + lw) < bw):
                    boxes.append((i, lx, ly, lw, lh, area))
        boxes.sort(key=lambda b: b[1])
        return boxes

    boxes = collect(allow_edge=False)
    if len(boxes) != target_len:
        boxes_edge = collect(allow_edge=True)
        if len(boxes_edge) == target_len or (not boxes and boxes_edge):
            boxes = boxes_edge

    if target_len == 1:
        boxes_full = collect(allow_edge=True, max_h_ratio=1.0)
        if len(boxes_full) > 1:
            med_h = float(np.median([b[4] for b in boxes_full]))
            med_a = float(np.median([b[5] for b in boxes_full]))
            pruned_full = [b for b in boxes_full if b[4] >= med_h * 0.56 and b[5] >= med_a * 0.22]
            if len(pruned_full) == 1:
                boxes_full = pruned_full
        if len(boxes_full) == 1 and (len(boxes) != 1 or boxes_full[0][5] > boxes[0][5] * 2):
            boxes = boxes_full

    # Если обнаружено больше контуров, чем букв — отбрасываем самые мелкие пылинки
    if len(boxes) > target_len and target_len > 0:
        med_h = float(np.median([b[4] for b in boxes]))
        med_a = float(np.median([b[5] for b in boxes]))
        pruned = [b for b in boxes if b[4] >= med_h * 0.56 and b[5] >= med_a * 0.22]
        if len(pruned) == target_len:
            boxes = pruned

    return boxes


def extract_letters_from_images(
    input_path: str,
    src_type: str,
    letters_dir: str,
    blocks_dir: str,
    search_mode: str = "bottom",
    ocr_conf: float = 0.35,
    use_cpu: bool = False,
    homoglyphs_mode: str = "none",
) -> Dict[str, str]:
    """
    Сканирует изображение или папку через EasyOCR + OpenCV.
    Возвращает словарь {char: path_to_clean_128x128_png} (один лучший/первый файл на каждую букву A-Z/a-z).
    """
    import cv2
    import easyocr

    os.makedirs(letters_dir, exist_ok=True)
    os.makedirs(blocks_dir, exist_ok=True)

    if src_type == "folder":
        image_paths = [
            os.path.join(input_path, f)
            for f in sorted(os.listdir(input_path))
            if Path(f).suffix.lower() in IMAGE_EXTS
        ]
    else:
        image_paths = [input_path]

    if not image_paths:
        raise FileNotFoundError(f"Изображения не найдены по пути: {input_path}")

    gpu_available = False
    if not use_cpu:
        try:
            import torch

            gpu_available = bool(torch.cuda.is_available())
        except Exception:
            gpu_available = False

    ocr_langs = ["ru", "en"] if ACTIVE_SCRIPT == "cyrillic" else ["en"]
    log(f"[2/6] EasyOCR ({'GPU' if gpu_available else 'CPU'}, {ocr_langs}): сканирование {len(image_paths)} изобр., режим '{search_mode}' ...")
    reader = easyocr.Reader(ocr_langs, gpu=gpu_available)

    def _pad_small_glyph(src_img):
        if max(src_img.shape[:2]) <= 256:
            edge_pixels = np.concatenate([src_img[0, :], src_img[-1, :], src_img[:, 0], src_img[:, -1]])
            bg_val = 255 if float(np.mean(edge_pixels)) >= 127.0 else 0
            border_val = (bg_val, bg_val, bg_val) if src_img.ndim == 3 else bg_val
            return cv2.copyMakeBorder(src_img, 24, 24, 24, 24, cv2.BORDER_CONSTANT, value=border_val)
        return src_img

    extracted_blocks = []
    for img_path in image_paths:
        img = read_image_unicode(img_path, cv2.IMREAD_COLOR)
        if img is None:
            continue

        roi = get_roi(img, search_mode)
        if roi.size == 0:
            continue
        roi_work = _pad_small_glyph(roi)
        results = reader.readtext(roi_work)
        if not results and search_mode != "full":
            roi_work = _pad_small_glyph(img)
            results = reader.readtext(roi_work)

        stem = Path(img_path).stem
        hg_ocr_map: Dict[str, str] = {}
        if ACTIVE_SCRIPT == "cyrillic":
            hg_ocr_pairs = (
                CYRILLIC_HOMOGLYPHS_EXTENDED
                if (homoglyphs_mode or "none").strip().lower() == "extended"
                else CYRILLIC_HOMOGLYPHS_STRICT
            )
            hg_ocr_map = {src_c: dst_c for src_c, dst_c in hg_ocr_pairs}

        for idx, (bbox, text, conf) in enumerate(results):
            mapped_chars = [hg_ocr_map.get(c, c) for c in text]
            clean_str = "".join(c for c in mapped_chars if c in ALL_LATIN)
            if conf < ocr_conf or len(clean_str) < 1:
                continue
            pts = np.array(bbox, dtype=np.int32)
            pad_box = 8 if len(clean_str) == 1 else 4
            x1 = max(0, int(pts[:, 0].min()) - pad_box)
            y1 = max(0, int(pts[:, 1].min()) - pad_box)
            x2 = min(roi_work.shape[1], int(pts[:, 0].max()) + pad_box)
            y2 = min(roi_work.shape[0], int(pts[:, 1].max()) + pad_box)
            block = roi_work[y1:y2, x1:x2]
            if block.size > 0:
                bp = os.path.join(blocks_dir, f"{stem}_b{idx}_{clean_str}.png")
                write_image_unicode(bp, block)
                extracted_blocks.append((bp, clean_str))

    saved_best: Dict[str, Tuple[int, str]] = {}
    counts: Dict[str, int] = {}

    for bp, clean_str in extracted_blocks:
        b_img = read_image_unicode(bp, cv2.IMREAD_GRAYSCALE)
        if b_img is None:
            continue
        _, b_bin = cv2.threshold(cv2.GaussianBlur(b_img, (3, 3), 0), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(b_bin, connectivity=8)
        bh, bw = b_img.shape
        boxes = _select_symbol_boxes(stats, bh, bw, len(clean_str))

        if len(boxes) != len(clean_str):
            log(f"      [пропуск] {os.path.basename(bp)} | текст='{clean_str}' | контуров={len(boxes)}")
            continue

        for ch, (cid, lx, ly, lw, lh, area) in zip(clean_str, boxes):
            y1, y2 = max(0, ly - 2), min(bh, ly + lh + 2)
            x1, x2 = max(0, lx - 2), min(bw, lx + lw + 2)
            mask = (labels[y1:y2, x1:x2] == cid).astype(np.uint8) * 255
            glyph_img = clean_and_center_glyph(b_img[y1:y2, x1:x2], mask)
            if glyph_img is None:
                continue
            prefix = "U_" if ch.isupper() else "L_"
            idx_c = counts.get(ch, 0)
            counts[ch] = idx_c + 1
            fname = f"{prefix}{ch}.png" if idx_c == 0 else f"{prefix}{ch}_{idx_c}.png"
            out_p = os.path.join(letters_dir, fname)
            write_image_unicode(out_p, glyph_img)

            # Предпочитаем экземпляр с наибольшим исходным разрешением (площадью)
            prev = saved_best.get(ch)
            if prev is None or area > prev[0]:
                saved_best[ch] = (int(area), out_p)

    result = {ch: info[1] for ch, info in sorted(saved_best.items(), key=lambda kv: CHAR_TO_ID[kv[0]])}
    found_u = "".join(c for c in LATIN_UPPER if c in result)
    found_l = "".join(c for c in LATIN_LOWER if c in result)
    log(f"      Извлечено букв ({len(result)}/{len(ALL_LATIN)}): заглавные [{found_u or '—'}], строчные [{found_l or '—'}].")
    if not result:
        raise RuntimeError(
            "Не удалось извлечь ни одной буквы активного алфавита. Попробуйте другой --search-mode "
            "(например, 'full') или уменьшите --ocr-conf (например, 0.2)."
        )
    return result


def inspect_input_font(font_path: str, letters_dir: str) -> Tuple[Dict[str, str], Dict[int, str]]:
    """
    Читает .ttf/.otf через fontTools (без FontForge):
      • возвращает found_latin: {char: png_128x128_path} для существующих A-Z/a-z
      • возвращает all_existing_cmap: {codepoint: glyph_name} для ВСЕХ непустых глифов шрифта
        (цифры, пунктуация, кириллица и т.д. будут бережно перенесены в выходной шрифт).
    """
    from fontTools.pens.boundsPen import BoundsPen
    from fontTools.ttLib import TTFont

    os.makedirs(letters_dir, exist_ok=True)
    tt = TTFont(font_path)
    cmap = tt.getBestCmap() or {}
    glyph_set = tt.getGlyphSet()

    all_existing: Dict[int, str] = {}
    for cp, gname in cmap.items():
        if gname not in glyph_set:
            continue
        bp = BoundsPen(glyph_set)
        glyph_set[gname].draw(bp)
        if bp.bounds is not None:
            all_existing[cp] = gname

    pil_font = ImageFont.truetype(font_path, 96)
    found_latin: Dict[str, str] = {}
    for ch in ALL_LATIN:
        cp = ord(ch)
        if cp not in all_existing:
            continue
        canvas = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 255)
        draw = ImageDraw.Draw(canvas)
        bbox = pil_font.getbbox(ch)
        if bbox is None:
            continue
        w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        if w <= 0 or h <= 0:
            continue
        draw.text(((CANVAS_SIZE - w) // 2 - bbox[0], (CANVAS_SIZE - h) // 2 - bbox[1]), ch, fill=0, font=pil_font)
        prefix = "U_" if ch.isupper() else "L_"
        out_p = os.path.join(letters_dir, f"{prefix}{ch}.png")
        canvas.save(out_p)
        found_latin[ch] = out_p

    tt.close()
    found_u = "".join(c for c in LATIN_UPPER if c in found_latin)
    found_l = "".join(c for c in LATIN_LOWER if c in found_latin)
    non_latin_cnt = sum(1 for cp in all_existing if cp not in {ord(c) for c in ALL_LATIN} and cp != 32)
    script_label = "кириллица" if ACTIVE_SCRIPT == "cyrillic" else ("алфавит" if ACTIVE_SCRIPT == "custom" else "латиница")
    log(
        f"[2/6] Анализ шрифта {os.path.basename(font_path)}: "
        f"{script_label} {len(found_latin)}/{len(ALL_LATIN)} (загл. [{found_u or '—'}], строч. [{found_l or '—'}]), "
        f"прочих непустых глифов (цифры/знаки/пр.): {non_latin_cnt}."
    )
    if not found_latin:
        raise RuntimeError(f"Во входном шрифте нет ни одной буквы активного алфавита ({script_label}) для использования как эталон.")
    return found_latin, all_existing


# ---------------------------------------------------------------------------
# Этап 4. Векторизация PNG -> TTF и pure-Python TTF -> SFD (без FontForge!)
# ---------------------------------------------------------------------------

def vectorize_png_to_contours(png_path: str, potrace_bin: str, turdsize: int = 12, blur_radius: float = 0.0) -> Tuple[List[List[Tuple]], Tuple[float, float, float, float]]:
    """Бинаризует PNG, запускает potrace -> SVG и возвращает (contours, viewbox)."""
    from PIL import ImageFilter

    img = Image.open(png_path).convert("L")
    if blur_radius > 0:
        img = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))

    arr = np.asarray(img, dtype=np.uint8)
    # Простой порог Оцу на numpy
    hist, _ = np.histogram(arr, bins=256, range=(0, 256))
    total = arr.size
    sum_total = float(np.dot(np.arange(256), hist))
    sum_b = 0.0
    w_b = 0
    max_var = -1.0
    thresh = 127
    for t in range(256):
        w_b += int(hist[t])
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += t * int(hist[t])
        m_b = sum_b / w_b
        m_f = (sum_total - sum_b) / w_f
        var = w_b * w_f * (m_b - m_f) ** 2
        if var > max_var:
            max_var = var
            thresh = t

    bw = np.where(arr <= thresh, 0, 255).astype(np.uint8)
    tmp_bmp = png_path + ".potrace.bmp"
    tmp_svg = png_path + ".potrace.svg"
    try:
        Image.fromarray(bw, mode="L").convert("1").save(tmp_bmp)
        cmd = [potrace_bin, tmp_bmp, "-s", "-t", str(turdsize), "-o", tmp_svg]
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if res.returncode != 0:
            raise RuntimeError(f"Ошибка potrace для {png_path}:\n{res.stderr or res.stdout}")
        return parse_svg_contours(tmp_svg)
    finally:
        for p in (tmp_bmp, tmp_svg):
            if os.path.exists(p):
                os.remove(p)


def _dummy_placeholder_contours(ascent: float = 800.0) -> List[List[Tuple]]:
    """Минимальный валидный квадратный контур-заглушка для отсутствующих слотов при сборке датасета DVF2."""
    s = 40.0
    x0, y0 = 260.0, ascent * 0.45
    return [[("M", (x0, y0)), ("L", (x0 + s, y0)), ("L", (x0 + s, y0 + s)), ("L", (x0, y0 + s)), ("Z",)]]


def _tmp_glyph_name(ch: str) -> str:
    """Возвращает безопасное ASCII-имя глифа для таблицы post (format 2.0 поддерживает только latin-1)."""
    cp = ord(ch)
    return f"g_{ch}" if cp < 128 else f"uni{cp:04X}"


def build_dvf2_input_ttf(
    letters_map: Dict[str, str],
    out_ttf_path: str,
    potrace_bin: str,
    blur_radius: float = 0.0,
) -> None:
    """
    Собирает временный .ttf (upm=1000, ascent=800, descent=-200) с реальными
    векторизованными буквами (из картинок) и лёгкими заглушками в отсутствующих слотах,
    чтобы data_utils/write_data_to_dirs.py корректно сформировал все позиции активного алфавита.
    """
    from fontTools.fontBuilder import FontBuilder
    from fontTools.pens.cu2quPen import Cu2QuPen
    from fontTools.pens.ttGlyphPen import TTGlyphPen

    upm = 1000
    ascent = 800
    descent = -200
    glyph_order = [".notdef", "space"] + [_tmp_glyph_name(ch) for ch in ALL_LATIN]
    cmap = {32: "space"}
    for ch in ALL_LATIN:
        cmap[ord(ch)] = _tmp_glyph_name(ch)

    glyphs = {}
    metrics = {}

    empty_pen = TTGlyphPen(None)
    glyphs[".notdef"] = empty_pen.glyph()
    metrics[".notdef"] = (500, 0)
    glyphs["space"] = TTGlyphPen(None).glyph()
    metrics["space"] = (350, 0)

    # Измеряем медианную высоту найденных букв (для пропорционального масштаба заглавных и строчных)
    raw_cache = {}
    for ch, png_p in letters_map.items():
        cs, vb = vectorize_png_to_contours(png_p, potrace_bin, turdsize=10, blur_radius=blur_radius)
        bb = contours_bbox(cs)
        if bb is not None and (bb[2] - bb[0]) > 1e-3 and (bb[3] - bb[1]) > 1e-3:
            raw_cache[ch] = (cs, bb)

    for ch in ALL_LATIN:
        gname = _tmp_glyph_name(ch)
        if ch in raw_cache:
            cs, (x0, y0, x1, y1) = raw_cache[ch]
            bw, bh = x1 - x0, y1 - y0
            target_h = 700.0 if ch.isupper() else 520.0
            sc = target_h / bh
            tx_center = (x0 + x1) * 0.5
            # Переворот Y из SVG (вниз) в шрифтовые координаты (вверх), нижний край на baseline=0
            transformed = []
            for c in cs:
                nc = []
                for op in c:
                    k = op[0]
                    if k in ("M", "L"):
                        nx = (op[1][0] - tx_center) * sc + (bw * sc * 0.5 + 60.0)
                        ny = (y1 - op[1][1]) * sc
                        nc.append((k, (nx, ny)))
                    elif k == "C":
                        pts = []
                        for p in op[1:]:
                            nx = (p[0] - tx_center) * sc + (bw * sc * 0.5 + 60.0)
                            ny = (y1 - p[1]) * sc
                            pts.append((nx, ny))
                        nc.append(("C", pts[0], pts[1], pts[2]))
                    elif k == "Z":
                        nc.append(("Z",))
                transformed.append(nc)
            transformed = normalize_winding(transformed, outer_ccw=False)
            adv = int(round(max(260.0, bw * sc + 120.0)))
        else:
            transformed = normalize_winding(_dummy_placeholder_contours(ascent), outer_ccw=False)
            adv = 560

        tt_pen = TTGlyphPen(None)
        q_pen = Cu2QuPen(tt_pen, max_err=1.0, reverse_direction=False)
        draw_contours_to_pen(transformed, q_pen)
        glyphs[gname] = tt_pen.glyph()
        metrics[gname] = (adv, 0)

    fb = FontBuilder(upm, isTTF=True)
    fb.setupGlyphOrder(glyph_order)
    fb.setupCharacterMap(cmap)
    fb.setupGlyf(glyphs)
    fb.setupHorizontalMetrics(metrics)
    fb.setupHorizontalHeader(ascent=ascent, descent=descent)
    fb.setupNameTable({"familyName": "DVF2TempInput", "styleName": "Regular"})
    fb.setupOS2(sTypoAscender=ascent, sTypoDescender=descent, usWinAscent=ascent, usWinDescent=abs(descent))
    fb.setupPost()
    fb.save(out_ttf_path)


def prepare_complete_latin_ttf(source_font_path: str, out_ttf_path: str) -> None:
    """
    Копирует существующие латинские глифы из входного .ttf/.otf в чистый временный TTF
    (upm=1000, ascent=800, descent=-200) и заполняет пустые слоты минимальными заглушками,
    чтобы data_utils/write_data_to_dirs.py не отбросил шрифт.
    """
    from fontTools.fontBuilder import FontBuilder
    from fontTools.pens.boundsPen import BoundsPen
    from fontTools.pens.cu2quPen import Cu2QuPen
    from fontTools.pens.recordingPen import DecomposingRecordingPen
    from fontTools.pens.transformPen import TransformPen
    from fontTools.pens.ttGlyphPen import TTGlyphPen
    from fontTools.ttLib import TTFont

    src = TTFont(source_font_path)
    src_upm = float(src["head"].unitsPerEm)
    scale = 1000.0 / src_upm
    src_cmap = src.getBestCmap() or {}
    gset = src.getGlyphSet()
    hmtx = src["hmtx"]

    ascent, descent = 800, -200
    glyph_order = [".notdef", "space"] + [_tmp_glyph_name(ch) for ch in ALL_LATIN]
    cmap = {32: "space"}
    glyphs = {".notdef": TTGlyphPen(None).glyph(), "space": TTGlyphPen(None).glyph()}
    metrics = {".notdef": (500, 0), "space": (350, 0)}

    for ch in ALL_LATIN:
        gname = _tmp_glyph_name(ch)
        cp = ord(ch)
        cmap[cp] = gname
        has_glyph = False
        if cp in src_cmap and src_cmap[cp] in gset:
            src_gn = src_cmap[cp]
            bp = BoundsPen(gset)
            gset[src_gn].draw(bp)
            if bp.bounds is not None:
                rec = DecomposingRecordingPen(gset)
                gset[src_gn].draw(rec)
                tt_pen = TTGlyphPen(None)
                q_pen = Cu2QuPen(tt_pen, max_err=1.0, reverse_direction=False)
                t_pen = TransformPen(q_pen, (scale, 0, 0, scale, 0, 0))
                rec.replay(t_pen)
                glyphs[gname] = tt_pen.glyph()
                adv = int(round(hmtx[src_gn][0] * scale))
                lsb = int(round(hmtx[src_gn][1] * scale))
                metrics[gname] = (max(100, adv), lsb)
                has_glyph = True
        if not has_glyph:
            # Используем существующий эталонный глиф как донор (как в рабочей Colab-версии),
            # чтобы не вносить искусственные квадраты в статистику relax_rep / phase 2.
            donor_pref = CYRILLIC_BASE_REFS_8 if ACTIVE_SCRIPT == "cyrillic" else ("H", "E", "L", "I", "O", "A", "T", "F", "C", "N")
            donor_pool = [c for c in donor_pref if _tmp_glyph_name(c) in glyphs and c != ch]
            if not donor_pool:
                donor_pool = [c for c in ALL_LATIN if _tmp_glyph_name(c) in glyphs and c != ch]
            if donor_pool:
                d_ch = donor_pool[1] if (ch == "B" and len(donor_pool) > 1) else donor_pool[0]
                d_gn = _tmp_glyph_name(d_ch)
                glyphs[gname] = glyphs[d_gn]
                metrics[gname] = metrics[d_gn]
            else:
                tt_pen = TTGlyphPen(None)
                q_pen = Cu2QuPen(tt_pen, max_err=1.0, reverse_direction=False)
                draw_contours_to_pen(normalize_winding(_dummy_placeholder_contours(ascent), outer_ccw=False), q_pen)
                glyphs[gname] = tt_pen.glyph()
                metrics[gname] = (560, 0)

    src.close()

    fb = FontBuilder(1000, isTTF=True)
    fb.setupGlyphOrder(glyph_order)
    fb.setupCharacterMap(cmap)
    fb.setupGlyf(glyphs)
    fb.setupHorizontalMetrics(metrics)
    fb.setupHorizontalHeader(ascent=ascent, descent=descent)
    fb.setupNameTable({"familyName": "DVF2TempInput", "styleName": "Regular"})
    fb.setupOS2(sTypoAscender=ascent, sTypoDescender=descent, usWinAscent=ascent, usWinDescent=abs(descent))
    fb.setupPost()
    fb.save(out_ttf_path)


class SFDWriterPen:
    """
    Pure-Python BasePen-совместимый генератор секции SplineSet для формата FontForge SFD.
    Автоматически повышает квадратичные сплайны TrueType до точных кубических Безье.
    """

    def __init__(self) -> None:
        self.lines: List[str] = []
        self._cur: Optional[Tuple[float, float]] = None
        self._start: Optional[Tuple[float, float]] = None
        self._last_line_start: Optional[Tuple[float, float]] = None

    @staticmethod
    def _fmt(v: float) -> str:
        return f"{v:.3f}".rstrip("0").rstrip(".") if abs(v) >= 1e-4 else "0"

    @staticmethod
    def _point_to_line_dist(pt: Tuple[float, float], a: Tuple[float, float], b: Tuple[float, float]) -> float:
        vx, vy = b[0] - a[0], b[1] - a[1]
        seg_len = math.hypot(vx, vy)
        if seg_len < 1e-6:
            return math.hypot(pt[0] - a[0], pt[1] - a[1])
        return abs(vx * (a[1] - pt[1]) - vy * (a[0] - pt[0])) / seg_len

    def moveTo(self, p0):
        self._cur = (float(p0[0]), float(p0[1]))
        self._start = self._cur
        self._last_line_start = None
        self.lines.append(f"{self._fmt(self._cur[0])} {self._fmt(self._cur[1])} m 1")

    def lineTo(self, p1):
        p = (float(p1[0]), float(p1[1]))
        if self._cur is not None and math.hypot(p[0] - self._cur[0], p[1] - self._cur[1]) < 0.1:
            return
        # Схлопываем почти коллинеарные последовательные отрезки (экономит длину последовательности без потери формы)
        if (
            self._last_line_start is not None
            and self._cur is not None
            and self.lines
            and self.lines[-1].endswith(" l 1")
            and self._point_to_line_dist(self._cur, self._last_line_start, p) < 0.8
        ):
            self.lines[-1] = f" {self._fmt(p[0])} {self._fmt(p[1])} l 1"
            self._cur = p
            return
        self._last_line_start = self._cur
        self.lines.append(f" {self._fmt(p[0])} {self._fmt(p[1])} l 1")
        self._cur = p

    def curveTo(self, *points):
        self._last_line_start = None
        if len(points) == 3 and self._cur is not None:
            c1, c2, end = points
            self.lines.append(
                f" {self._fmt(c1[0])} {self._fmt(c1[1])} "
                f"{self._fmt(c2[0])} {self._fmt(c2[1])} "
                f"{self._fmt(end[0])} {self._fmt(end[1])} c 1"
            )
            self._cur = (float(end[0]), float(end[1]))
        elif len(points) > 3:
            # Редко встречающиеся high-order сплайны — упрощаем последовательно
            for pt in points:
                self.lineTo(pt)

    def qCurveTo(self, *points):
        if not points:
            return
        if points[-1] is None:
            # Замкнутая последовательность одних off-curve точек
            pts = list(points[:-1])
            start = ((pts[-1][0] + pts[0][0]) * 0.5, (pts[-1][1] + pts[0][1]) * 0.5)
            self.moveTo(start)
            pts.append(pts[0])
            for idx in range(len(pts) - 1):
                end = ((pts[idx][0] + pts[idx + 1][0]) * 0.5, (pts[idx][1] + pts[idx + 1][1]) * 0.5)
                c1, c2, e = _quad_to_cubic(self._cur, pts[idx], end)
                self.curveTo(c1, c2, e)
            return

        if self._cur is None:
            return
        end_pt = (float(points[-1][0]), float(points[-1][1]))
        off_pts = [(float(p[0]), float(p[1])) for p in points[:-1]]
        if not off_pts:
            self.lineTo(end_pt)
            return
        for idx in range(len(off_pts)):
            ctrl = off_pts[idx]
            if idx < len(off_pts) - 1:
                nxt = off_pts[idx + 1]
                mid = ((ctrl[0] + nxt[0]) * 0.5, (ctrl[1] + nxt[1]) * 0.5)
                c1, c2, e = _quad_to_cubic(self._cur, ctrl, mid)
            else:
                c1, c2, e = _quad_to_cubic(self._cur, ctrl, end_pt)
            self.curveTo(c1, c2, e)

    def closePath(self):
        if self._cur is not None and self._start is not None:
            if math.hypot(self._cur[0] - self._start[0], self._cur[1] - self._start[1]) > 0.5:
                self.lineTo(self._start)
        self._last_line_start = None

    def endPath(self):
        self._last_line_start = None

    def addComponent(self, baseGlyphName, transformation):
        # Композиты обрабатываются на уровне DecomposingPen выше
        pass


def _dump_wdd_diagnostics(wdd_path: str, rr_path: str, data_root: str, font_sfds_test: str,
                          wdd_res: Optional[subprocess.CompletedProcess],
                          rr_res: Optional[subprocess.CompletedProcess],
                          dst_sfd: str,
                          dst_sfd_dir: str = "",
                          lang: str = "eng") -> str:
    lines = [f"После write_data_to_dirs.py и relax_rep.py не создана папка {lang}/test/0."]
    lines.append("--- Дерево vecfont_dataset ---")
    for root_d, dirs_d, files_d in os.walk(data_root):
        lines.append(f"  {os.path.relpath(root_d, data_root)}: dirs={dirs_d} files={files_d[:12]}")
    lines.append(f"--- Дерево font_sfds/{lang}/test ---")
    for root_d, dirs_d, files_d in os.walk(font_sfds_test):
        szs = [f"{fn}({os.path.getsize(os.path.join(root_d, fn))}B)" for fn in sorted(files_d)[:12]]
        suffix = f" ...(+{len(files_d) - 12})" if len(files_d) > 12 else ""
        lines.append(f"  {os.path.relpath(root_d, font_sfds_test)}: dirs={dirs_d} files={szs}{suffix}")
    if wdd_res is not None:
        lines.append(f"--- write_data_to_dirs.py (rc={wdd_res.returncode}) ---")
        if (wdd_res.stdout or "").strip():
            lines.append("STDOUT: " + wdd_res.stdout.strip()[-1200:])
        if (wdd_res.stderr or "").strip():
            lines.append("STDERR: " + wdd_res.stderr.strip()[-1200:])
    if rr_res is not None:
        lines.append(f"--- relax_rep.py (rc={rr_res.returncode}) ---")
        if (rr_res.stdout or "").strip():
            lines.append("STDOUT: " + rr_res.stdout.strip()[-800:])
        if (rr_res.stderr or "").strip():
            lines.append("STDERR: " + rr_res.stderr.strip()[-800:])
    # Содержимое data/font_sfds/<lang>/log/ (точные причины отбраковки глифов/шрифтов)
    log_dir = os.path.abspath(os.path.join(font_sfds_test, os.pardir, "log"))
    if os.path.isdir(log_dir):
        log_files = sorted(glob.glob(os.path.join(log_dir, "*")))
        lines.append(f"--- Логи {log_dir} ({len(log_files)} файл.) ---")
        for lf in log_files[:5]:
            if os.path.isfile(lf):
                ltxt = open(lf, "r", encoding="utf-8", errors="replace").read().strip()
                lines.append(f"  [{os.path.basename(lf)}]: {ltxt[:1200]}")
    # Статистика SFD (число символов и строк/узлов на букву)
    if dst_sfd_dir and os.path.isdir(dst_sfd_dir):
        sfd_files = sorted(glob.glob(os.path.join(dst_sfd_dir, "*.sfd")))
        cnt_info = []
        for sf in sfd_files:
            stxt = open(sf, "r", encoding="utf-8", errors="replace").read()
            n_ops = sum(1 for ln in stxt.splitlines() if ln.strip().endswith((" m 1", " l 1", " c 1")))
            cnt_info.append((os.path.basename(sf), n_ops))
        if cnt_info:
            max_fn, max_n = max(cnt_info, key=lambda x: x[1])
            lines.append(f"--- Per-glyph SFD: count={len(cnt_info)}, max_nodes={max_n} ({max_fn}), sample={cnt_info[:6]} ---")
        sample_sfd = os.path.join(dst_sfd_dir, "0000_00.sfd")
        if os.path.isfile(sample_sfd):
            stxt = open(sample_sfd, "r", encoding="utf-8", errors="replace").read().splitlines()[:18]
            lines.append("--- Пример 0000_00.sfd ---")
            lines.extend("  " + ln[:120] for ln in stxt)
        sample_txt = os.path.join(dst_sfd_dir, "0000_00.txt")
        if os.path.isfile(sample_txt):
            ttxt = open(sample_txt, "r", encoding="utf-8", errors="replace").read().strip()[:400]
            lines.append(f"--- Пример 0000_00.txt ---: {ttxt}")
    elif os.path.isfile(dst_sfd):
        sfd_txt = open(dst_sfd, "r", encoding="utf-8", errors="replace").read()
        blocks = sfd_txt.split("StartChar: ")[1:]
        cnt_info = []
        for b in blocks:
            ch_name = b.splitlines()[0].strip() if b else "?"
            n_ops = sum(1 for ln in b.splitlines() if ln.strip().endswith((" m 1", " l 1", " c 1")))
            cnt_info.append((ch_name, n_ops))
        if cnt_info:
            max_ch, max_n = max(cnt_info, key=lambda x: x[1])
            lines.append(f"--- SFD: chars={len(cnt_info)}, max_nodes={max_n} (glyph={max_ch}), sample={cnt_info[:6]} ---")
    # Точный фрагмент write_data_to_dirs.py (строки 35..110: чтение char_desp_f, sfd и валидация)
    if os.path.isfile(wdd_path):
        wlines = open(wdd_path, "r", encoding="utf-8", errors="replace").read().splitlines()
        lines.append("--- write_data_to_dirs.py (строки 35..110) ---")
        for idx in range(35, min(len(wlines), 110) + 1):
            lines.append(f"  {idx}: {wlines[idx - 1][:160]}")
        conv_path = os.path.join(os.path.dirname(wdd_path), "convert_ttf_to_sfd.py")
        if os.path.isfile(conv_path):
            clines = open(conv_path, "r", encoding="utf-8", errors="replace").read().splitlines()
            lines.append("--- convert_ttf_to_sfd.py (ключевые строки) ---")
            chits = [
                f"  {i}: {ln[:160]}"
                for i, ln in enumerate(clines, 1)
                if any(k in ln for k in (".sfd", ".txt", "write(", "Spline", "export", "boundingBox", "width", "ascent", "descent", "format(", "open("))
            ]
            lines.extend(chits[:45])
    return "\n".join(lines)


def restrict_ttf_to_selected_refs(ttf_path: str, selected_refs: Sequence[str], out_ttf_path: str) -> Tuple[str, Dict[str, int]]:
    """
    Оставляет в dvf2_input.ttf только выбранные эталонные буквы, а остальные слоты
    заполняет самым компактным эталоном-донором (для 'B' — вторым по компактности),
    предотвращая отбраковку шрифта из-за длинных кривых на неиспользуемых буквах.
    """
    from fontTools.fontBuilder import FontBuilder
    from fontTools.pens.recordingPen import DecomposingRecordingPen
    from fontTools.pens.cu2quPen import Cu2QuPen
    from fontTools.pens.ttGlyphPen import TTGlyphPen
    from fontTools.ttLib import TTFont

    tt = TTFont(ttf_path)
    upm = int(tt["head"].unitsPerEm)
    ascent = int(tt["hhea"].ascent)
    descent = int(tt["hhea"].descent)
    cmap = tt.getBestCmap() or {}
    gset = tt.getGlyphSet()
    hmtx = tt["hmtx"]

    # Считаем число команд (сложность) каждой выбранной эталонной буквы
    ref_counts: Dict[str, int] = {}
    ref_glyphs: Dict[str, Tuple[object, Tuple[int, int]]] = {}
    for ch in selected_refs:
        cp = ord(ch)
        if cp not in cmap or cmap[cp] not in gset:
            continue
        gn = cmap[cp]
        rec = DecomposingRecordingPen(gset)
        gset[gn].draw(rec)
        ref_counts[ch] = len(rec.value)
        tt_pen = TTGlyphPen(None)
        q_pen = Cu2QuPen(tt_pen, max_err=1.0, reverse_direction=False)
        rec.replay(q_pen)
        ref_glyphs[ch] = (tt_pen.glyph(), (int(hmtx[gn][0]), int(hmtx[gn][1])))
    tt.close()

    if not ref_glyphs:
        shutil.copy2(ttf_path, out_ttf_path)
        return "?", {}

    ordered = sorted(ref_glyphs.keys(), key=lambda c: ref_counts.get(c, 9999))
    donor_main = ordered[0]
    donor_alt = ordered[1] if len(ordered) > 1 else ordered[0]

    def _tmp_gname(c: str) -> str:
        return f"g_{c}" if ord(c) < 128 else f"uni{ord(c):04X}"

    glyph_order = [".notdef", "space"] + [_tmp_gname(ch) for ch in ALL_LATIN]
    new_cmap = {32: "space"}
    new_glyphs = {".notdef": TTGlyphPen(None).glyph(), "space": TTGlyphPen(None).glyph()}
    new_metrics = {".notdef": (500, 0), "space": (350, 0)}

    for ch in ALL_LATIN:
        gn = _tmp_gname(ch)
        new_cmap[ord(ch)] = gn
        if ch in ref_glyphs:
            new_glyphs[gn], new_metrics[gn] = ref_glyphs[ch]
        else:
            d_ch = donor_alt if ch == "B" else donor_main
            new_glyphs[gn], new_metrics[gn] = ref_glyphs[d_ch]

    fb = FontBuilder(upm, isTTF=True)
    fb.setupGlyphOrder(glyph_order)
    fb.setupCharacterMap(new_cmap)
    fb.setupGlyf(new_glyphs)
    fb.setupHorizontalMetrics(new_metrics)
    fb.setupHorizontalHeader(ascent=ascent, descent=descent)
    fb.setupNameTable({"familyName": "DVF2TempInput", "styleName": "Regular"})
    fb.setupOS2(sTypoAscender=ascent, sTypoDescender=descent, usWinAscent=ascent, usWinDescent=abs(descent))
    fb.setupPost()
    fb.save(out_ttf_path)
    return donor_main, ref_counts


def write_sfd_from_ttfont(ttf_path: str, sfd_path: str) -> None:
    """
    Конвертирует TTF/OTF в текстовый формат FontForge Spline Font Database (.sfd)
    чисто на fontTools — БЕЗ установки FontForge!
    """
    from fontTools.pens.transformPen import TransformPen
    from fontTools.ttLib import TTFont

    tt = TTFont(ttf_path)
    upm = float(tt["head"].unitsPerEm)
    scale = 1000.0 / upm
    hhea = tt["hhea"]
    ascent = int(round(hhea.ascent * scale))
    descent = int(round(abs(hhea.descent * scale)))
    cmap = tt.getBestCmap() or {}
    gset = tt.getGlyphSet()
    hmtx = tt["hmtx"]

    # DecomposingRecordingPen корректно раскрывает составные глифы во всех версиях fontTools
    from fontTools.pens.recordingPen import DecomposingRecordingPen

    header = [
        "SplineFontDB: 3.0",
        "FontName: DVF2TempInput",
        "FullName: DVF2TempInput",
        "FamilyName: DVF2TempInput",
        "Weight: Regular",
        "Version: 001.000",
        f"Ascent: {ascent}",
        f"Descent: {descent}",
        "LayerCount: 2",
        "Layer: 0 0 \"Back\" 1",
        "Layer: 1 0 \"Fore\" 0",
        "Encoding: UnicodeBmp",
        "UnicodeInterp: none",
        f"BeginChars: 65536 {len(ALL_LATIN)}",
        "",
    ]
    blocks = list(header)

    for idx, ch in enumerate(ALL_LATIN):
        cp = ord(ch)
        if cp not in cmap or cmap[cp] not in gset:
            continue
        gname = cmap[cp]
        adv = int(round(hmtx[gname][0] * scale))
        sfd_pen = SFDWriterPen()
        t_pen = TransformPen(sfd_pen, (scale, 0, 0, scale, 0, 0))
        rec = DecomposingRecordingPen(gset)
        gset[gname].draw(rec)
        rec.replay(t_pen)

        blocks.append(f"StartChar: {ch if cp < 128 else f'uni{cp:04X}'}")
        blocks.append(f"Encoding: {cp} {cp} {idx}")
        blocks.append(f"Width: {adv}")
        blocks.append("Flags: W")
        blocks.append("LayerCount: 2")
        blocks.append("Fore")
        if sfd_pen.lines:
            blocks.append("SplineSet")
            blocks.extend(sfd_pen.lines)
            blocks.append("EndSplineSet")
        blocks.append("EndChar")
        blocks.append("")

    blocks.append("EndChars")
    blocks.append("EndSplineFont")
    blocks.append("")

    os.makedirs(os.path.dirname(sfd_path) or ".", exist_ok=True)
    with open(sfd_path, "w", encoding="utf-8") as f:
        f.write("\n".join(blocks))
    tt.close()


# ---------------------------------------------------------------------------
# Этап 5. Подготовка vecfont_dataset и запуск test_few_shot.py
# ---------------------------------------------------------------------------

def _detect_glyph_img_size(repo_dir: str) -> int:
    """Определяет ожидаемый размер растров в data_utils/write_glyph_imgs.py (обычно 64)."""
    wgi = os.path.join(repo_dir, "data_utils", "write_glyph_imgs.py")
    if os.path.isfile(wgi):
        txt = open(wgi, "r", encoding="utf-8", errors="replace").read()
        for val in (64, 128):
            if re.search(rf"(img_size|size)\s*=\s*{val}\b", txt):
                return val
    return 64


def _inspect_script_flags(script_path: str) -> Dict[str, Optional[str]]:
    """
    Читает argparse-аргументы скрипта из data_utils/ через AST (без его запуска),
    возвращает словарь {flag_name: default_str_or_None}.
    """
    flags: Dict[str, Optional[str]] = {}
    if not os.path.isfile(script_path):
        return flags
    text = open(script_path, "r", encoding="utf-8", errors="replace").read()
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return flags

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not (isinstance(func, ast.Attribute) and func.attr == "add_argument"):
            continue
        if not node.args:
            continue
        arg0 = node.args[0]
        if not (isinstance(arg0, ast.Constant) and isinstance(arg0.value, str)):
            continue
        flag_name = arg0.value
        default_val: Optional[str] = None
        for kw in node.keywords:
            if kw.arg == "default" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                default_val = kw.value.value
        flags[flag_name] = default_val
    return flags


def _wdd_expects_per_glyph_sfd(script_path: str) -> bool:
    """
    Определяет, ожидает ли write_data_to_dirs.py один .sfd на весь шрифт (False)
    или папку на каждый шрифт (например, 0000/) с отдельными файлами
    0000_00.sfd..0000_51.sfd (+ .txt) на каждую букву (True).
    """
    if not os.path.isfile(script_path):
        return False
    text = open(script_path, "r", encoding="utf-8", errors="replace").read()
    # Шаблон официального yizhiwang96/deepvecfont-v2:
    # cur_font_sfd_dir = os.path.join(sdf_path, font_id)
    # '{}_{num:0{width}}.sfd'.format(font_id, num=char_id, width=num_chars_w)
    if (
        "cur_font_sfd_dir" in text
        or "num_chars_w" in text
        or re.search(r"\{[^}]*\}_\{[^}]*\}\.sfd", text)
        or re.search(r"\.format\([^\n]*char_id[^\n]*\).*\.sfd", text)
    ):
        return True
    if re.search(r"StartChar:|EndSplineSet", text):
        return False
    if re.search(r"os\.path\.join\([^\n]*\b(sfd|sdf)_path\b[^\n]*\bfont_id\b[^\n]*\.sfd", text, re.IGNORECASE):
        return True
    if re.search(r"\.sfd\b", text) and re.search(r"os\.listdir\([^\n]*font", text):
        return True
    return False


def _detect_per_glyph_format(wdd_path: str, conv_path: str) -> Dict[str, object]:
    """
    Проверяет write_data_to_dirs.py и convert_ttf_to_sfd.py (без их запуска),
    чтобы точно подобрать имена файлов и стиль заголовков .sfd / .txt.
    """
    wdd_txt = open(wdd_path, "r", encoding="utf-8", errors="replace").read() if os.path.isfile(wdd_path) else ""
    conv_txt = open(conv_path, "r", encoding="utf-8", errors="replace").read() if os.path.isfile(conv_path) else ""
    combined = wdd_txt + "\n" + conv_txt
    uses_font_id_prefix = bool(
        re.search(r"\{[^}]*\}_\{[^}]*\}\.sfd", wdd_txt)
        or ("font_id" in wdd_txt and "char_id" in wdd_txt and "num_chars_w" in wdd_txt)
    )
    expects_txt = ".txt" in wdd_txt and ("char_desp" in wdd_txt or "{}_{num" in wdd_txt)
    txt_is_json = bool(re.search(r"json\.load\(\s*char_desp_f", wdd_txt))
    sfd_has_header = bool(
        "SplineFontDB" in combined or "StartChar:" in combined or "BeginChars" in combined
    )
    return {
        "uses_font_id_prefix": uses_font_id_prefix,
        "expects_txt": expects_txt,
        "txt_is_json": txt_is_json,
        "sfd_has_header": sfd_has_header,
    }


def _fmt_sfd_num(v: float) -> str:
    return f"{v:.3f}".rstrip("0").rstrip(".") if abs(v) >= 1e-4 else "0"


def _parse_sfd_op(line: str) -> Tuple[str, List[float]]:
    tokens = [t for t in line.split(" ") if t]
    cmd = tokens[-2]
    args = [float(t) for t in tokens[:-2]]
    return cmd, args


def _format_sfd_op(cmd: str, args: Sequence[float]) -> str:
    coords = " ".join(_fmt_sfd_num(v) for v in args)
    return f"{coords} {cmd} 1" if cmd == "m" else f" {coords} {cmd} 1"


def _simplify_sfd_lines(lines: Sequence[str], max_cmds: int = 48) -> List[str]:
    """
    Ужимает список команд SFD (m/l/c) до max_cmds (например, 48 для max_seq_len=51 или 80 для max_seq_len=81),
    минимально искажая форму эталона:
      1. Внутри каждого контура последовательно схлопывает пары соседних сегментов с наименьшей
         геометрической ошибкой (l+l->l, c+l->c, l+c->c, c+c->c).
      2. Если контуров слишком много (мелкие островки/пылинки), удаляет наименьший по площади.
    """
    parsed = [_parse_sfd_op(ln) for ln in lines if ln.strip()]
    if len(parsed) <= max_cmds:
        return [_format_sfd_op(c, a) for c, a in parsed]

    # Разбиваем на отдельные замкнутые контуры по 'm'
    contours: List[List[Tuple[str, List[float]]]] = []
    for op in parsed:
        if op[0] == "m" or not contours:
            contours.append([op])
        else:
            contours[-1].append(op)

    def _contour_area(ct: Sequence[Tuple[str, List[float]]]) -> float:
        pts = [tuple(a[-2:]) for _, a in ct]
        if len(pts) < 3:
            return 0.0
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return (max(xs) - min(xs)) * (max(ys) - min(ys))

    def _total_len() -> int:
        return sum(len(ct) for ct in contours)

    def _merge_cost(p0: Tuple[float, float], op1: Tuple[str, List[float]], op2: Tuple[str, List[float]]) -> Tuple[float, Tuple[str, List[float]]]:
        c1, a1 = op1
        c2, a2 = op2
        p1 = (a1[-2], a1[-1])
        p2 = (a2[-2], a2[-1])
        # Высота треугольника (отклонение p1 от хорды p0->p2)
        vx, vy = p2[0] - p0[0], p2[1] - p0[1]
        seg = math.hypot(vx, vy)
        h_err = (abs(vx * (p0[1] - p1[1]) - vy * (p0[0] - p1[0])) / seg) if seg > 1e-6 else math.hypot(p1[0] - p0[0], p1[1] - p0[1])

        if c1 == "l" and c2 == "l":
            return h_err, ("l", [p2[0], p2[1]])
        if c1 == "c" and c2 == "l":
            # Сохраняем начальную касательную кривой и плавно ведём к p2
            ctrl1 = (a1[0], a1[1])
            ctrl2 = ((a1[2] + p1[0] + p2[0]) / 3.0, (a1[3] + p1[1] + p2[1]) / 3.0)
            return h_err + 1.5, ("c", [ctrl1[0], ctrl1[1], ctrl2[0], ctrl2[1], p2[0], p2[1]])
        if c1 == "l" and c2 == "c":
            ctrl1 = ((p0[0] + p1[0] + a2[0]) / 3.0, (p0[1] + p1[1] + a2[1]) / 3.0)
            ctrl2 = (a2[2], a2[3])
            return h_err + 1.5, ("c", [ctrl1[0], ctrl1[1], ctrl2[0], ctrl2[1], p2[0], p2[1]])
        # c + c -> c (сглаживаем стык двух соседних кубических дуг)
        d1 = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        d2 = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        w1 = (d1 + d2) / max(d1, 1e-3) if d1 > 1e-3 else 1.0
        w2 = (d1 + d2) / max(d2, 1e-3) if d2 > 1e-3 else 1.0
        w1 = min(w1, 2.0)
        w2 = min(w2, 2.0)
        ctrl1 = (p0[0] + (a1[0] - p0[0]) * w1, p0[1] + (a1[1] - p0[1]) * w1)
        ctrl2 = (p2[0] + (a2[2] - p2[0]) * w2, p2[1] + (a2[3] - p2[1]) * w2)
        return h_err + 0.5 * math.hypot(a1[2] - a2[0], a1[3] - a2[1]) * 0.15, (
            "c",
            [ctrl1[0], ctrl1[1], ctrl2[0], ctrl2[1], p2[0], p2[1]],
        )

    # Убираем вырожденные контуры из 1-2 команд, если нужно место
    while _total_len() > max_cmds and len(contours) > 1:
        tiny_idxs = [i for i, ct in enumerate(contours) if len(ct) <= 2]
        if not tiny_idxs:
            break
        contours.pop(tiny_idxs[-1])

    # Итеративно сливаем пары с наименьшей геометрической ошибкой
    while _total_len() > max_cmds:
        best = None  # (cost, ct_idx, op_idx, merged_op)
        for ci, ct in enumerate(contours):
            if len(ct) <= 3:
                continue
            for oi in range(1, len(ct) - 1):
                p0 = (ct[oi - 1][1][-2], ct[oi - 1][1][-1])
                cost, merged = _merge_cost(p0, ct[oi], ct[oi + 1])
                if best is None or cost < best[0]:
                    best = (cost, ci, oi, merged)
        if best is None:
            # Крайний случай: слишком много мелких контуров — удаляем самый маленький (оставляя основной)
            if len(contours) <= 1:
                break
            areas = [(_contour_area(ct), i) for i, ct in enumerate(contours)]
            areas.sort()
            contours.pop(areas[0][1])
            continue
        _, ci, oi, merged = best
        contours[ci][oi : oi + 2] = [merged]

    out: List[str] = []
    for ct in contours:
        for c, a in ct:
            out.append(_format_sfd_op(c, a))
    return out


def write_per_glyph_sfds_from_ttfont(
    ttf_path: str,
    out_dir: str,
    font_id: str = "0000",
    uses_font_id_prefix: bool = True,
    write_txt: bool = True,
    txt_is_json: bool = False,
    sfd_has_header: bool = True,
    max_cmds: int = 48,
) -> Dict[str, int]:
    """
    Записывает отдельные .sfd и .txt файлы по одной букве БЕЗ FontForge в точном формате
    официального DeepVecFont-v2 (convert_ttf_to_sfd.py + write_data_to_dirs.py):
      • {font_id}_{char_id:02d}.sfd (<= max_cmds команд, под max_seq_len чекпоинта)
      • {font_id}_{char_id:02d}.txt (ровно 5 строк: unicode / width / vwidth / char_id / font_id)
    Возвращает словарь {char: num_sfd_ops}.
    """
    import json as _json
    from fontTools.pens.boundsPen import BoundsPen
    from fontTools.pens.recordingPen import DecomposingRecordingPen
    from fontTools.pens.transformPen import TransformPen
    from fontTools.ttLib import TTFont

    os.makedirs(out_dir, exist_ok=True)
    tt = TTFont(ttf_path)
    upm = float(tt["head"].unitsPerEm)
    scale = 1000.0 / upm
    hhea = tt["hhea"]
    ascent = int(round(hhea.ascent * scale))
    descent = int(round(abs(hhea.descent * scale)))
    cmap = tt.getBestCmap() or {}
    gset = tt.getGlyphSet()
    hmtx = tt["hmtx"]

    width_digits = max(2, len(str(len(ALL_LATIN))))
    op_counts: Dict[str, int] = {}

    for idx, ch in enumerate(ALL_LATIN):
        cp = ord(ch)
        if cp not in cmap or cmap[cp] not in gset:
            continue
        gname = cmap[cp]
        adv = max(1, int(round(hmtx[gname][0] * scale)))
        lsb = int(round(hmtx[gname][1] * scale))
        sfd_pen = SFDWriterPen()
        b_pen = BoundsPen(None)
        t_pen = TransformPen(sfd_pen, (scale, 0, 0, scale, 0, 0))
        bt_pen = TransformPen(b_pen, (scale, 0, 0, scale, 0, 0))
        rec = DecomposingRecordingPen(gset)
        gset[gname].draw(rec)
        rec.replay(t_pen)
        rec.replay(bt_pen)

        simplified_lines = _simplify_sfd_lines(sfd_pen.lines, max_cmds=max_cmds)
        bounds = b_pen.bounds or (0.0, 0.0, float(adv), float(ascent))
        xmin, ymin, xmax, ymax = [round(v, 2) for v in bounds]
        rsb = round(adv - xmax, 2)
        op_counts[ch] = len(simplified_lines)

        stem = f"{font_id}_{idx:0{width_digits}d}" if uses_font_id_prefix else f"{idx:0{width_digits}d}"

        sfd_char_name = ch if cp < 128 else f"uni{cp:04X}"
        if sfd_has_header:
            lines = [
                "SplineFontDB: 3.0",
                f"Ascent: {ascent}",
                f"Descent: {descent}",
                f"StartChar: {sfd_char_name}",
                f"Encoding: {cp} {cp} 0",
                f"Width: {adv}",
                "Flags: W",
                "LayerCount: 2",
                "Fore",
            ]
            if simplified_lines:
                lines.append("SplineSet")
                lines.extend(simplified_lines)
                lines.append("EndSplineSet")
            lines.extend(["EndChar", ""])
        else:
            lines = ["SplineSet", *simplified_lines, "EndSplineSet", ""] if simplified_lines else [""]

        with open(os.path.join(out_dir, f"{stem}.sfd"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        if write_txt:
            if txt_is_json:
                payload = {
                    "font_id": font_id,
                    "char_id": idx,
                    "char": ch,
                    "unicode": cp,
                    "width": adv,
                    "ascent": ascent,
                    "descent": descent,
                    "lsb": lsb,
                    "rsb": rsb,
                    "bbox": [xmin, ymin, xmax, ymax],
                }
                txt_content = _json.dumps(payload, ensure_ascii=False)
            else:
                # Точный 5-строчный контракт convert_ttf_to_sfd.py (строки 60-64) и write_data_to_dirs.py (строки 54-58)
                txt_content = (
                    f"{cp}\n"
                    f"{adv}\n"
                    "1000\n"
                    f"{idx:0{width_digits}d}\n"
                    f"{font_id}"
                )
            with open(os.path.join(out_dir, f"{stem}.txt"), "w", encoding="utf-8") as f:
                f.write(txt_content)

    tt.close()
    return op_counts


def render_glyph_imgs_pure_python(ttf_path: str, out_dir: str, img_size: int = 64) -> None:
    """Рендерит 52 латинские буквы (A-Z, a-z) без FontForge в точном порядке char_id 0..51."""
    os.makedirs(out_dir, exist_ok=True)
    font_px = int(round(img_size * 0.76))
    pil_font = ImageFont.truetype(ttf_path, font_px)
    for idx, ch in enumerate(ALL_LATIN):
        canvas = Image.new("L", (img_size, img_size), 255)
        draw = ImageDraw.Draw(canvas)
        bbox = pil_font.getbbox(ch)
        if bbox is not None:
            w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
            draw.text(((img_size - w) // 2 - bbox[0], (img_size - h) // 2 - bbox[1]), ch, fill=0, font=pil_font)
        canvas.save(os.path.join(out_dir, f"{idx:02d}.png"))


def _resolve_repo_path(base_dir: str, rel_or_abs: Optional[str], fallback: str) -> str:
    if not rel_or_abs:
        return fallback
    p = rel_or_abs.replace("/", os.sep).replace("\\", os.sep)
    if os.path.isabs(p):
        return p
    return os.path.abspath(os.path.join(base_dir, p))



_NO_MP_BOOTSTRAP = (
    "import multiprocessing as _mp, runpy as _runpy, sys as _sys\n"
    "class _SyncProcess:\n"
    "    def __init__(self, group=None, target=None, name=None, args=(), kwargs=None, *, daemon=None):\n"
    "        self._target = target\n"
    "        self._args = tuple(args) if args else ()\n"
    "        self._kwargs = dict(kwargs) if kwargs else {}\n"
    "        self.exitcode = 0\n"
    "    def start(self):\n"
    "        if self._target:\n"
    "            self._target(*self._args, **self._kwargs)\n"
    "    def join(self, timeout=None):\n"
    "        pass\n"
    "    def is_alive(self):\n"
    "        return False\n"
    "    def terminate(self):\n"
    "        pass\n"
    "class _SyncPool:\n"
    "    def __init__(self, processes=None, *args, **kwargs):\n"
    "        pass\n"
    "    def __enter__(self):\n"
    "        return self\n"
    "    def __exit__(self, *args):\n"
    "        pass\n"
    "    def map(self, func, iterable, *args, **kwargs):\n"
    "        return list(map(func, iterable))\n"
    "    def imap(self, func, iterable, *args, **kwargs):\n"
    "        return map(func, iterable)\n"
    "    def imap_unordered(self, func, iterable, *args, **kwargs):\n"
    "        return map(func, iterable)\n"
    "    def starmap(self, func, iterable, *args, **kwargs):\n"
    "        return [func(*a) for a in iterable]\n"
    "    def apply_async(self, func, args=(), kwds=None, callback=None, error_callback=None):\n"
    "        class _R:\n"
    "            def __init__(self, v): self._v = v\n"
    "            def get(self, timeout=None): return self._v\n"
    "        try:\n"
    "            val = func(*args, **(kwds or {}))\n"
    "            if callback: callback(val)\n"
    "            return _R(val)\n"
    "        except Exception as e:\n"
    "            if error_callback: error_callback(e)\n"
    "            raise\n"
    "    def close(self): pass\n"
    "    def join(self): pass\n"
    "    def terminate(self): pass\n"
    "_mp.Process = _SyncProcess\n"
    "_mp.Pool = _SyncPool\n"
    "if hasattr(_mp, 'context'):\n"
    "    _mp.context.BaseContext.Process = lambda self, *a, **kw: _SyncProcess(*a, **kw)\n"
    "_script = _sys.argv[1]\n"
    "_sys.argv = _sys.argv[1:]\n"
    "_runpy.run_path(_script, run_name='__main__')\n"
)


def _run_data_util_sync(script_name: str, args: Sequence[str], cwd: str) -> subprocess.CompletedProcess:
    """
    Запускает скрипт из data_utils/ в однопоточном режиме с синхронной подменой
    multiprocessing.Process / Pool. Это полностью устраняет на Windows ошибки
    'Can't get local object ...<locals>.process' и 'PermissionError: [WinError 5]' при spawn.
    """
    cmd = [sys.executable, "-c", _NO_MP_BOOTSTRAP, script_name, *args]
    return subprocess.run(
        cmd,
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def detect_ckpt_meta(ckpt_path: str, default_nshot: int = 4) -> Dict[str, Optional[int]]:
    """
    Автоматически определяет параметры чекпоинта DeepVecFont-v2:
      • ref_nshot   — по форме img_encoder.encode.0.weight.shape[1] (для 600.ckpt = 4)
      • char_num    — по форме img_decoder/bottleneck/embedding (52 = латиница, 64/66 = кириллица)
      • max_seq_len — по форме буфера позиционного кодирования *.posr.pe (51 или 71)
    """
    meta: Dict[str, Optional[int]] = {"ref_nshot": default_nshot, "char_num": None, "max_seq_len": None}
    try:
        import warnings
        import torch  # type: ignore

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            obj = torch.load(ckpt_path, map_location="cpu")
        state = obj.get("model", obj) if isinstance(obj, dict) else {}
        if not isinstance(state, dict):
            return meta
        norm_state = {
            (k[7:] if isinstance(k, str) and k.startswith("module.") else k): v
            for k, v in state.items()
        }
        w_img = norm_state.get("img_encoder.encode.0.weight")
        if w_img is not None and len(w_img.shape) >= 2:
            meta["ref_nshot"] = int(w_img.shape[1])

        # 1) Самый надёжный источник char_num: Transformer_decoder.cls_embedding = nn.Embedding(char_num, 512)
        for k in ("transformer_seqdec.cls_embedding.weight", "cls_embedding.weight"):
            t = norm_state.get(k)
            if t is not None and getattr(t, "ndim", 0) == 2:
                n_cls = int(t.shape[0])
                if 20 <= n_cls <= 256:
                    meta["char_num"] = n_cls
                    break

        # 2) ImageDecoder.decode.0 — это ConvTranspose2d(in_ch=bottleneck+char_num, out_ch, k, k)
        #    У ConvTranspose2d.weight форма (in_ch, out_ch, kH, kW), т.е. in_ch = shape[0].
        if meta["char_num"] is None:
            for k in ("img_decoder.decode.0.weight", "img_decoder.fc.weight", "img_decoder.main.0.weight"):
                t = norm_state.get(k)
                if t is not None and len(t.shape) >= 2:
                    c_in = int(t.shape[0]) if len(t.shape) == 4 else int(t.shape[1])
                    if not (540 <= c_in <= 768):
                        c_in = int(t.shape[1])
                    if 540 <= c_in <= 768:
                        cand = c_in - 512
                        if 20 <= cand <= 256:
                            meta["char_num"] = cand
                            break

        if meta["char_num"] is None:
            for k, t in norm_state.items():
                kl = k.lower()
                if ("char" in kl or "cls" in kl) and "emb" in kl and getattr(t, "ndim", 0) == 2:
                    n_cls = int(t.shape[0])
                    if 20 <= n_cls <= 256:
                        meta["char_num"] = n_cls
                        break

        # 3) max_seq_len из PositionalEncoding:
        #    transformer_main.posr.pe имеет длину == max_seq_len (напр. 51 или 81),
        #    а SVG_embedding.pos_encoding.pe имеет длину == max_seq_len + 1 (напр. 52 или 82).
        for k, t in norm_state.items():
            kl = k.lower()
            if kl.endswith("posr.pe") and getattr(t, "ndim", 0) == 3:
                cand_len = int(t.shape[0])
                if 16 <= cand_len <= 256:
                    meta["max_seq_len"] = cand_len
                    break
        if meta["max_seq_len"] is None:
            for k, t in norm_state.items():
                kl = k.lower()
                if kl.endswith("pos_encoding.pe") and getattr(t, "ndim", 0) == 3:
                    cand_len = int(t.shape[0]) - 1
                    if 16 <= cand_len <= 256:
                        meta["max_seq_len"] = cand_len
                        break
    except Exception:
        pass
    return meta


def detect_ckpt_nshot(ckpt_path: str, default: int = 4) -> int:
    """Автоматически определяет ожидаемый --ref_nshot из формы слоя img_encoder.encode.0.weight в чекпоинте."""
    val = detect_ckpt_meta(ckpt_path, default_nshot=default).get("ref_nshot")
    return int(val) if val else default


def _normalize_sequence_npy_max_len(
    font_dir: str,
    n_chars: int,
    target_max_len: int,
    feat_dim: int = 10,
) -> Tuple[int, int, bool]:
    """
    Согласует длину последовательности sequence.npy (и seq_len.npy) с target_max_len,
    которого ожидает чекпоинт / relax_rep.py / dataloader.py.
    Например, если локальный svg_utils.py использует MAX_SEQ_LEN=70 (71 шаг, размер 36920),
    а 600.ckpt обучен под max_seq_len=51 (размер 26520), аккуратно обрезает хвостовые нули
    (с сохранением EOS-токена) до 51.
    Возвращает (raw_max_len, final_max_len, changed).
    """
    seq_path = os.path.join(font_dir, "sequence.npy")
    len_path = os.path.join(font_dir, "seq_len.npy")
    if not os.path.isfile(seq_path) or n_chars <= 0 or target_max_len <= 1:
        return (target_max_len, target_max_len, False)

    seq_raw = np.load(seq_path)
    denom = n_chars * feat_dim
    if seq_raw.size == 0 or seq_raw.size % denom != 0:
        return (target_max_len, target_max_len, False)

    raw_max_len = int(seq_raw.size // denom)
    if raw_max_len == target_max_len:
        return (raw_max_len, target_max_len, False)

    seq_3d = seq_raw.reshape(n_chars, raw_max_len, feat_dim)
    out_3d = np.zeros((n_chars, target_max_len, feat_dim), dtype=seq_raw.dtype)
    copy_len = min(raw_max_len, target_max_len)
    out_3d[:, :copy_len, :] = seq_3d[:, :copy_len, :]

    if os.path.isfile(len_path):
        lens_raw = np.load(len_path)
        lens_shape = lens_raw.shape
        lens_flat = lens_raw.reshape(-1).copy()
        max_cmds = max(1, target_max_len - 1)
        for j in range(min(n_chars, len(lens_flat))):
            cl = int(lens_flat[j])
            if cl > max_cmds:
                lens_flat[j] = max_cmds
                # Обнуляем хвост и выставляем EOS-токен (cmd=0 one-hot) на позиции max_cmds
                out_3d[j, max_cmds:, :] = 0
                out_3d[j, max_cmds, 0] = 1
            elif raw_max_len < target_max_len and cl >= raw_max_len:
                out_3d[j, cl, 0] = 1
        np.save(len_path, lens_flat.reshape(lens_shape))

    np.save(seq_path, out_3d.reshape(n_chars, target_max_len * feat_dim))
    return (raw_max_len, target_max_len, True)


def resolve_script_mode(
    requested: str,
    ckpt_path: str,
    ckpt_char_num: Optional[int],
    charset_file: str = "",
    has_ckpt: bool = False,
) -> str:
    """
    Определяет режим алфавита:
      1) --charset-file (высший приоритет)
      2) явный --script latin / --script cyrillic (с проверкой конфликта с весами)
      3) при --script auto:
         • без --ckpt -> 'latin' (при сборке по Unicode-именам файлов алфавит не ограничивает символы)
         • с --ckpt -> char_num 64/66 = cyrillic; 52 с явным латинским маркером/600.ckpt = latin;
           иначе SystemExit с просьбой указать --charset-file или --script latin / --script cyrillic.
    """
    if charset_file:
        return "custom"
    req = (requested or "auto").strip().lower()
    name_l = os.path.basename(ckpt_path or "").lower()
    if req in ("latin", "cyrillic"):
        if has_ckpt and req == "latin" and ckpt_char_num in (64, 66):
            raise SystemExit(
                f"[ошибка] Конфликт параметров: задан --script latin, но чекпоинт '{os.path.basename(ckpt_path)}' "
                f"содержит {ckpt_char_num} символов (кириллица). Укажите --script cyrillic или --charset-file."
            )
        return req
    if not has_ckpt:
        return "latin"
    if ckpt_char_num in (64, 66):
        return "cyrillic"
    if any(tok in name_l for tok in ("cyr", "rus", "кирил")):
        return "cyrillic"
    if ckpt_char_num == 52 and (
        name_l == "600.ckpt"
        or any(tok in name_l for tok in ("eng", "lat", "latin"))
    ):
        return "latin"
    raise SystemExit(
        f"[ошибка] Не удалось однозначно определить алфавит чекпоинта '{os.path.basename(ckpt_path)}' "
        f"(char_num={ckpt_char_num if ckpt_char_num is not None else 'неизвестно'}). "
        "Укажите явно --charset-file <файл> либо --script latin / --script cyrillic."
    )


def select_diverse_refs(
    valid_chars: Sequence[str],
    n_shot: int,
    explicit_refs: Optional[Sequence[str]] = None,
) -> List[str]:
    """
    Выбирает ровно n_shot разнообразных эталонных букв для DeepVecFont-v2:
      • Если пользователь указал --refs (например, 'E,O,A,S'), проверяем и используем их.
      • Иначе берём по одной букве из стилевых групп активного алфавита (латиница или кириллица).
    """
    avail_set = {ch for ch in valid_chars if ch in CHAR_TO_ID}
    if explicit_refs:
        cleaned = []
        for ch in explicit_refs:
            ch = ch.strip()
            if len(ch) == 1 and ch in avail_set and ch not in cleaned:
                cleaned.append(ch)
        if len(cleaned) != n_shot:
            raise ValueError(
                f"В --refs указано {len(cleaned)} валидных букв ({''.join(cleaned)}), "
                f"а чекпоинт требует ровно {n_shot}. Доступные буквы: {''.join(sorted(avail_set, key=lambda c: CHAR_TO_ID[c]))}"
            )
        return sorted(cleaned, key=lambda c: CHAR_TO_ID[c])

    if len(avail_set) < n_shot:
        raise ValueError(
            f"Найдено слишком мало уникальных букв ({len(avail_set)}): {''.join(sorted(avail_set))}. "
            f"Для выбранного чекпоинта нужно минимум {n_shot}."
        )

    selected: List[str] = []
    # Для 8-shot кириллицы предпочитаем базовый обучающий набор чекпоинта (А, В, Н, О, а, д, к, о)
    if ACTIVE_SCRIPT == "cyrillic" and n_shot == len(CYRILLIC_BASE_REFS_8):
        for ch in CYRILLIC_BASE_REFS_8:
            if ch in avail_set and ch not in selected:
                selected.append(ch)
        if len(selected) == n_shot:
            return sorted(selected, key=lambda c: CHAR_TO_ID[c])

    for grp in ACTIVE_STYLE_GROUPS:
        if len(selected) >= n_shot:
            break
        for ch in grp:
            if ch in avail_set and ch not in selected:
                selected.append(ch)
                break

    if len(selected) < n_shot:
        rest = sorted([c for c in avail_set if c not in selected], key=lambda c: CHAR_TO_ID[c])
        need = n_shot - len(selected)
        if len(rest) <= need:
            selected.extend(rest)
        else:
            idxs = np.linspace(0, len(rest) - 1, need, dtype=int)
            selected.extend(rest[i] for i in idxs)

    return sorted(selected[:n_shot], key=lambda c: CHAR_TO_ID[c])


def _measure_ttf_glyph_complexity(ttf_path: Optional[str]) -> Dict[str, int]:
    """
    Возвращает оценку сложности каждого глифа активного алфавита (число точек/команд контура).
    Используется, чтобы в первых четвёрках эталонов отдавать предпочтение более «чистым» и простым
    буквам (без монстров вроде 591-точечной Q, которые сильно теряют форму при сжатии до 48 команд).
    """
    if not ttf_path or not os.path.isfile(ttf_path):
        return {}
    counts: Dict[str, int] = {}
    try:
        from fontTools.pens.recordingPen import DecomposingRecordingPen
        from fontTools.ttLib import TTFont

        tt = TTFont(ttf_path)
        cmap = tt.getBestCmap() or {}
        gset = tt.getGlyphSet()
        for ch in ALL_LATIN:
            gname = cmap.get(ord(ch))
            if not gname or gname not in gset:
                continue
            try:
                rec = DecomposingRecordingPen(gset)
                gset[gname].draw(rec)
                # Учитываем и число операций, и число контрольных точек
                n_pts = sum(len(args) for _, args in rec.value)
                counts[ch] = int(n_pts)
            except Exception:
                continue
        tt.close()
    except Exception:
        return {}
    return counts


def generate_diverse_ref_quads(
    valid_chars: Sequence[str],
    n_shot: int,
    count: int = 4,
    exclude_keys: Optional[set] = None,
    complexity_map: Optional[Dict[str, int]] = None,
) -> List[List[str]]:
    """
    Генерирует count разных, неповторяющихся четвёрок эталонов из доступных букв шрифта
    для интерактивного сравнения стилей (латиница или кириллица).
    При передаче complexity_map предпочитает более компактные (чистые) глифы внутри групп.
    """
    avail_set = {ch for ch in valid_chars if ch in CHAR_TO_ID}
    cmap = complexity_map or {}

    def _sort_key(c: str) -> Tuple[int, int]:
        return (cmap.get(c, 10**6), CHAR_TO_ID[c]) if cmap else (0, CHAR_TO_ID[c])

    avail_sorted = sorted(avail_set, key=_sort_key)
    if len(avail_sorted) < n_shot:
        return []
    excl = set(exclude_keys or set())
    result: List[List[str]] = []
    seen = set(excl)

    def _try_add(cands: Sequence[str]) -> bool:
        uniq = sorted({c for c in cands if c in avail_set}, key=lambda c: CHAR_TO_ID[c])
        if len(uniq) != n_shot:
            return False
        key = "".join(uniq)
        if key in seen:
            return False
        seen.add(key)
        result.append(uniq)
        return True

    # 0) Для 8-shot кириллицы первым всегда предлагаем базовый обучающий набор (А, В, Н, О, а, д, к, о)
    if ACTIVE_SCRIPT == "cyrillic" and n_shot == len(CYRILLIC_BASE_REFS_8):
        if all(c in avail_set for c in CYRILLIC_BASE_REFS_8):
            _try_add(CYRILLIC_BASE_REFS_8)

    # 1) Сдвиги по стилевым группам (прямые / овалы / диагонали / кривые), начиная с самых простых.
    #    При n_shot > числа групп (например, 8-shot при 4 группах) добираем по кругу с разными смещениями.
    grp_avail = [sorted([c for c in g if c in avail_set], key=_sort_key) for g in ACTIVE_STYLE_GROUPS]
    non_empty = [g for g in grp_avail if g]
    if non_empty:
        max_depth = max(len(g) for g in non_empty)
        n_grp = len(non_empty)
        for shift in range(max_depth * 3):
            if len(result) >= count:
                break
            pick: List[str] = []
            seen_pick = set()
            for slot in range(n_shot):
                g = non_empty[slot % n_grp]
                round_idx = slot // n_grp
                for step_off in range(len(g)):
                    cand = g[(shift + slot + round_idx + step_off) % len(g)]
                    if cand not in seen_pick:
                        seen_pick.add(cand)
                        pick.append(cand)
                        break
            _try_add(pick)

    # 2) Детерминированные равномерные комбинации по всему алфавиту
    n_av = len(avail_sorted)
    for step in range(1, n_av):
        for start in range(n_av):
            if len(result) >= count:
                break
            pick = [avail_sorted[(start + k * step) % n_av] for k in range(n_shot)]
            _try_add(pick)
        if len(result) >= count:
            break

    return result


def build_imgs_64_npy(ttf_path: str, out_npy_path: str, real_letters_png: Optional[Dict[str, str]] = None, img_size: int = 64) -> None:
    """
    Формирует imgs_64.npy формы (52, img_size, img_size) uint8 (255=фон, 0=штрих) —
    именно в том формате, который ожидает write_data_to_dirs.py и test_few_shot.py (как в Colab Cell 6).
    """
    imgs = np.full((len(ALL_LATIN), img_size, img_size), 255, dtype=np.uint8)
    font_px = int(round(img_size * 0.76))
    pil_font = ImageFont.truetype(ttf_path, font_px)

    fallback_png = None
    if real_letters_png:
        for ch in ALL_LATIN:
            if ch in real_letters_png and os.path.isfile(real_letters_png[ch]):
                fallback_png = real_letters_png[ch]
                break

    for idx, ch in enumerate(ALL_LATIN):
        if real_letters_png and ch in real_letters_png and os.path.isfile(real_letters_png[ch]):
            im = Image.open(real_letters_png[ch]).convert("L").resize((img_size, img_size), Image.Resampling.LANCZOS)
            imgs[idx] = np.asarray(im, dtype=np.uint8)
        elif fallback_png:
            im = Image.open(fallback_png).convert("L").resize((img_size, img_size), Image.Resampling.LANCZOS)
            imgs[idx] = np.asarray(im, dtype=np.uint8)
        else:
            canvas = Image.new("L", (img_size, img_size), 255)
            draw = ImageDraw.Draw(canvas)
            bbox = pil_font.getbbox(ch)
            if bbox is not None:
                w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
                draw.text(((img_size - w) // 2 - bbox[0], (img_size - h) // 2 - bbox[1]), ch, fill=0, font=pil_font)
            imgs[idx] = np.asarray(canvas, dtype=np.uint8)

    os.makedirs(os.path.dirname(out_npy_path) or ".", exist_ok=True)
    np.save(out_npy_path, imgs)


def run_dvf2_pipeline(
    repo_dir: str,
    ckpt_path: str,
    temp_ttf_path: str,
    valid_chars: Sequence[str],
    real_letters_png: Optional[Dict[str, str]] = None,
    n_samples: int = 10,
    max_seq_len: int = 0,
    ref_nshot_limit: int = 0,
    explicit_refs: Optional[Sequence[str]] = None,
    use_cpu: bool = False,
    target_chars: Optional[Sequence[str]] = None,
) -> str:
    """
    Полный мост к DeepVecFont-v2 (без FontForge), выровненный с рабочей Colab-версией:
      1. Создаёт data/char_set/<lang>.txt ('rus' для кириллицы, 'eng' для латиницы) и чистые каталоги
      2. Конвертирует 0000.ttf -> SFD через pure-Python fontTools (с max_cmds = max_seq_len - 1) + imgs_64.npy
      3. Один раз запускает write_data_to_dirs.py (test), relax_rep.py (test),
         сохраняет font_id.npy='0', копирует <lang>/test/0 -> <lang>/train/0 и запускает --split train --phase 2
      4. Автоматически определяет ref_nshot/max_seq_len из чекпоинта и выбирает эталоны
      5. Вызывает test_few_shot.py с --data_root data/vecfont_dataset и возвращает путь к svgs_single
    """
    data_utils_dir = os.path.join(repo_dir, "data_utils")
    data_dir = os.path.join(repo_dir, "data")
    wdd_path = os.path.join(data_utils_dir, "write_data_to_dirs.py")
    rr_path = os.path.join(data_utils_dir, "relax_rep.py")
    tfs_path = os.path.join(repo_dir, "test_few_shot.py")

    wdd_flags = _inspect_script_flags(wdd_path)
    rr_flags = _inspect_script_flags(rr_path)
    tfs_flags = _inspect_script_flags(os.path.join(repo_dir, "options.py"))
    tfs_flags.update(_inspect_script_flags(tfs_path))

    lang = active_dvf2_language()

    # Автосоздание data/char_set/<lang>.txt (отсутствует в чистом git clone репозитория)
    charset_dir = os.path.join(data_dir, "char_set")
    os.makedirs(charset_dir, exist_ok=True)
    charset_path = os.path.join(charset_dir, f"{lang}.txt")
    with open(charset_path, "w", encoding="utf-8") as cf:
        cf.write(ALL_LATIN)

    # Единая структура папок DeepVecFont-v2 (без trailing underscore!)
    font_ttfs_base = os.path.join(data_dir, "font_ttfs")
    font_sfds_base = os.path.join(data_dir, "font_sfds")
    font_imgs_base = os.path.join(data_dir, "font_imgs")
    data_root = os.path.join(data_dir, "vecfont_dataset")
    legacy_root = os.path.join(data_dir, "vecfont_dataset_")

    for d in (font_ttfs_base, font_sfds_base, font_imgs_base, data_root, legacy_root):
        if os.path.exists(d):
            shutil.rmtree(d)

    font_ttfs_test = os.path.join(font_ttfs_base, lang, "test")
    font_sfds_test = os.path.join(font_sfds_base, lang, "test")
    font_imgs_test = os.path.join(font_imgs_base, lang, "test")
    os.makedirs(font_ttfs_test, exist_ok=True)
    os.makedirs(font_sfds_test, exist_ok=True)
    os.makedirs(font_imgs_test, exist_ok=True)
    os.makedirs(data_root, exist_ok=True)

    # Сначала определяем ref_nshot и max_seq_len из чекпоинта (для 600.ckpt: 4-shot, 51; для 80_2800.ckpt: 8-shot, 81),
    # чтобы оставить в 0000.ttf только выбранные эталоны и согласовать лимит команд Безье и длину последовательности.
    ckpt_meta = detect_ckpt_meta(ckpt_path, default_nshot=4)
    ckpt_nshot = int(ckpt_meta.get("ref_nshot") or 4)
    ckpt_max_seq_len = ckpt_meta.get("max_seq_len")
    if max_seq_len and max_seq_len > 0:
        eff_max_seq_len = int(max_seq_len)
    elif ckpt_max_seq_len:
        eff_max_seq_len = int(ckpt_max_seq_len)
    else:
        eff_max_seq_len = DEFAULT_MAX_SEQ_LEN
    eff_max_cmds = max(1, eff_max_seq_len - 1)

    if ref_nshot_limit and ref_nshot_limit > 0 and ref_nshot_limit != ckpt_nshot:
        log(f"      [внимание] --ref-nshot={ref_nshot_limit}, но чекпоинт {os.path.basename(ckpt_path)} обучен под {ckpt_nshot}-shot — использую {ckpt_nshot}.")
    n_shot = ckpt_nshot
    selected_refs = select_diverse_refs(valid_chars, n_shot=n_shot, explicit_refs=explicit_refs)
    ref_ids = [CHAR_TO_ID[ch] for ch in selected_refs]
    ref_ids_str = ",".join(str(i) for i in ref_ids)
    ref_chars_str = "".join(selected_refs)

    dst_ttf = os.path.join(font_ttfs_test, "0000.ttf")
    dst_sfd = os.path.join(font_sfds_test, "0000.sfd")
    dst_sfd_dir = os.path.join(font_sfds_test, "0000")
    donor_main, ref_cmd_counts = restrict_ttf_to_selected_refs(temp_ttf_path, selected_refs, dst_ttf)
    log(f"      Эталоны ({n_shot}): {ref_chars_str} (ids={ref_ids_str}, команд={ref_cmd_counts}) | язык={lang} | донор={donor_main}")

    per_glyph_sfd = _wdd_expects_per_glyph_sfd(wdd_path)
    conv_path = os.path.join(data_utils_dir, "convert_ttf_to_sfd.py")
    log(f"[3/6] Конвертация TTF -> SFD (pure-Python fontTools, max_cmds={eff_max_cmds}) -> {font_sfds_test}")
    if per_glyph_sfd:
        fmt_cfg = _detect_per_glyph_format(wdd_path, conv_path)
        op_counts = write_per_glyph_sfds_from_ttfont(
            dst_ttf,
            dst_sfd_dir,
            font_id="0000",
            uses_font_id_prefix=bool(fmt_cfg["uses_font_id_prefix"]),
            write_txt=bool(fmt_cfg["expects_txt"]),
            txt_is_json=bool(fmt_cfg["txt_is_json"]),
            sfd_has_header=bool(fmt_cfg["sfd_has_header"]),
            max_cmds=eff_max_cmds,
        )
        max_op_ch = max(op_counts, key=lambda c: op_counts[c]) if op_counts else "?"
        max_op_n = op_counts.get(max_op_ch, 0)
        log(
            f"      Per-glyph режим: {len(op_counts)} файлов в {dst_sfd_dir} "
            f"(prefix={'0000_' if fmt_cfg['uses_font_id_prefix'] else ''}, txt={fmt_cfg['expects_txt']}, "
            f"max_cmds={eff_max_cmds}, max_ops={max_op_n} на '{max_op_ch}')."
        )
    else:
        write_sfd_from_ttfont(dst_ttf, dst_sfd)
        os.makedirs(dst_sfd_dir, exist_ok=True)

    # Всегда пишем imgs_{img_size}.npy прямо в font_sfds/<lang>/test/0000/ (как в рабочей Colab Cell 6)
    img_size = _detect_glyph_img_size(repo_dir)
    imgs_npy_path = os.path.join(dst_sfd_dir, f"imgs_{img_size}.npy")
    log(f"[4/6] Подготовка imgs_{img_size}.npy ({img_size}x{img_size}) и vecfont_dataset ...")
    build_imgs_64_npy(dst_ttf, imgs_npy_path, real_letters_png=real_letters_png, img_size=img_size)
    render_glyph_imgs_pure_python(dst_ttf, os.path.join(font_imgs_test, "0000"), img_size=img_size)

    def _flag_wants_split_subdir(flags: Dict[str, Optional[str]], flag_name: str, fallback_base: str, fallback_test: str) -> str:
        dflt = (flags.get(flag_name) or "").replace("\\", "/")
        return fallback_test if dflt.rstrip("/").endswith(("/train", "/test")) else fallback_base

    wdd_res = None
    rr_res = None
    # 1) write_data_to_dirs.py --split test (ровно один раз)
    if os.path.isfile(wdd_path):
        wdd_cmd = ["write_data_to_dirs.py"]
        if "--split" in wdd_flags:
            wdd_cmd += ["--split", "test"]
        if "--language" in wdd_flags:
            wdd_cmd += ["--language", lang]
        if "--sfd_path" in wdd_flags:
            wdd_cmd += ["--sfd_path", _flag_wants_split_subdir(wdd_flags, "--sfd_path", font_sfds_base, font_sfds_test)]
        if "--img_path" in wdd_flags:
            wdd_cmd += ["--img_path", _flag_wants_split_subdir(wdd_flags, "--img_path", font_imgs_base, font_imgs_test)]
        if "--imgs_path" in wdd_flags:
            wdd_cmd += ["--imgs_path", _flag_wants_split_subdir(wdd_flags, "--imgs_path", font_imgs_base, font_imgs_test)]
        if "--ttf_path" in wdd_flags:
            wdd_cmd += ["--ttf_path", _flag_wants_split_subdir(wdd_flags, "--ttf_path", font_ttfs_base, font_ttfs_test)]
        if "--output_path" in wdd_flags:
            wdd_cmd += ["--output_path", data_root]
        if "--data_path" in wdd_flags:
            wdd_cmd += ["--data_path", data_root]

        log(f"      Запуск write_data_to_dirs.py --split test (out={data_root}) ...")
        wdd_res = _run_data_util_sync(wdd_cmd[0], wdd_cmd[1:], cwd=data_utils_dir)
        res = wdd_res
        if (res.stdout or "").strip():
            log("      [wdd] " + " | ".join(ln.strip() for ln in res.stdout.strip().splitlines()[-3:]))
        if res.returncode != 0:
            raise RuntimeError(
                "Ошибка в deepvecfont-v2/data_utils/write_data_to_dirs.py\n"
                f"Команда: {' '.join(wdd_cmd)}\n"
                f"Флаги скрипта: {wdd_flags}\n"
                f"{res.stdout}\n{res.stderr}"
            )

    # 1.5) Согласуем длину последовательности sequence.npy с чекпоинтом (например, 71 -> 51 или 81 под чекпоинт)
    test_0_dir_pre = os.path.join(data_root, lang, "test", "0")
    if not os.path.isdir(test_0_dir_pre):
        alt_0_pre = os.path.join(data_root, "test", "0")
        if os.path.isdir(alt_0_pre):
            test_0_dir_pre = alt_0_pre
    if os.path.isdir(test_0_dir_pre):
        raw_ml, final_ml, ml_changed = _normalize_sequence_npy_max_len(
            test_0_dir_pre,
            n_chars=len(ALL_LATIN),
            target_max_len=eff_max_seq_len,
        )
        if ml_changed:
            log(
                f"      [совместимость] sequence.npy имеет max_len={raw_ml} (из локального svg_utils.py), "
                f"нормализован под max_seq_len={final_ml} чекпоинта {os.path.basename(ckpt_path)}."
            )

    # 2) relax_rep.py --split test (ровно один раз)
    if os.path.isfile(rr_path):
        rr_cmd = ["relax_rep.py"]
        if "--split" in rr_flags:
            rr_cmd += ["--split", "test"]
        if "--language" in rr_flags:
            rr_cmd += ["--language", lang]
        if "--output_path" in rr_flags:
            rr_cmd += ["--output_path", data_root]
        if "--data_path" in rr_flags:
            rr_cmd += ["--data_path", data_root]
        if "--data_root" in rr_flags:
            rr_cmd += ["--data_root", data_root]
        if "--n_chars" in rr_flags:
            rr_cmd += ["--n_chars", str(len(ALL_LATIN))]
        if "--max_len" in rr_flags:
            rr_cmd += ["--max_len", str(eff_max_seq_len)]

        log(f"      Запуск relax_rep.py --split test (out={data_root}, lang={lang}, max_len={eff_max_seq_len}) ...")
        rr_res = _run_data_util_sync(rr_cmd[0], rr_cmd[1:], cwd=data_utils_dir)
        res = rr_res
        if (res.stdout or "").strip():
            log("      [relax] " + " | ".join(ln.strip() for ln in res.stdout.strip().splitlines()[-3:]))
        if res.returncode != 0:
            raise RuntimeError(
                "Ошибка в deepvecfont-v2/data_utils/relax_rep.py\n"
                f"Команда: {' '.join(rr_cmd)}\n"
                f"Флаги скрипта: {rr_flags}\n"
                f"{res.stdout}\n{res.stderr}"
            )

    # 3) font_id.npy='0' + копия test/0 -> train/0 + write_data_to_dirs.py --split train --phase 2
    test_0_dir = os.path.join(data_root, lang, "test", "0")
    if not os.path.isdir(test_0_dir):
        alt_0 = os.path.join(data_root, "test", "0")
        if os.path.isdir(alt_0):
            os.makedirs(os.path.dirname(test_0_dir), exist_ok=True)
            shutil.copytree(alt_0, test_0_dir, dirs_exist_ok=True)
    if not os.path.isdir(test_0_dir):
        raise RuntimeError(
            _dump_wdd_diagnostics(wdd_path, rr_path, data_root, font_sfds_test, wdd_res, rr_res, dst_sfd, dst_sfd_dir=dst_sfd_dir, lang=lang)
        )

    np.save(os.path.join(test_0_dir, "font_id.npy"), np.array("0"))
    train_0_dir = os.path.join(data_root, lang, "train", "0")
    os.makedirs(os.path.dirname(train_0_dir), exist_ok=True)
    if os.path.exists(train_0_dir):
        shutil.rmtree(train_0_dir)
    shutil.copytree(test_0_dir, train_0_dir)

    if os.path.isfile(wdd_path) and "--phase" in wdd_flags:
        phase2_cmd = ["write_data_to_dirs.py"]
        if "--language" in wdd_flags:
            phase2_cmd += ["--language", lang]
        if "--sfd_path" in wdd_flags:
            phase2_cmd += ["--sfd_path", font_sfds_base]
        if "--output_path" in wdd_flags:
            phase2_cmd += ["--output_path", data_root]
        phase2_cmd += ["--split", "train", "--phase", "2"]
        log("      Запуск write_data_to_dirs.py --split train --phase 2 ...")
        res = _run_data_util_sync(phase2_cmd[0], phase2_cmd[1:], cwd=data_utils_dir)
        if res.returncode != 0:
            log(f"      [предупреждение] phase 2 вернул ошибку ({(res.stderr or res.stdout).strip()[-200:]}) — продолжаю.")

    # 4) Эталоны уже отобраны до сборки SFD (n_shot, ref_ids_str, ref_chars_str)

    # 5) Копирование чекпоинта и запуск test_few_shot.py
    exp_dir = os.path.join(repo_dir, "experiments", f"{DEFAULT_EXP_NAME}_{DEFAULT_MODEL_NAME}")
    ckpt_dir = os.path.join(exp_dir, "checkpoints")
    res_dir = os.path.join(exp_dir, "results")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    run_res_dir = os.path.join(res_dir, "0000")
    if os.path.exists(run_res_dir):
        shutil.rmtree(run_res_dir)

    ckpt_filename = os.path.basename(ckpt_path)
    shutil.copy2(ckpt_path, os.path.join(ckpt_dir, ckpt_filename))

    env = os.environ.copy()
    if use_cpu:
        env["CUDA_VISIBLE_DEVICES"] = ""

    target_ids: List[int] = []
    if target_chars:
        target_ids = sorted({CHAR_TO_ID[c] for c in target_chars if c in CHAR_TO_ID})
        if target_ids:
            env["DVF2_TARGET_CHAR_IDS"] = ",".join(str(i) for i in target_ids)

    tfs_data_root = "data/vecfont_dataset"
    trg_desc = (
        f" | Точечные буквы ({len(target_ids)}): {''.join(ID_TO_CHAR[i] for i in target_ids)}"
        if target_ids
        else f" | Алфавит: {ACTIVE_SCRIPT} ({len(ALL_LATIN)})"
    )
    log(
        f"[5/6] Запуск DeepVecFont-v2 ({ckpt_filename}) | data_root={tfs_data_root}"
        f" | language={lang} | char_num={len(ALL_LATIN)} | max_seq_len={eff_max_seq_len}"
        f" | Эталоны ({n_shot}): {ref_chars_str} (ids={ref_ids_str}) | Сэмплов: {n_samples}{trg_desc} ..."
    )
    cmd = [
        sys.executable,
        "test_few_shot.py",
        "--mode", "test",
        "--name_exp", DEFAULT_EXP_NAME,
        "--model_name", DEFAULT_MODEL_NAME,
        "--data_root", tfs_data_root,
        "--language", lang,
        "--batch_size", "1",
        "--n_samples", str(n_samples),
        "--ref_nshot", str(n_shot),
        "--ref_char_ids", ref_ids_str,
        "--name_ckpt", ckpt_filename,
    ]
    if "--char_num" in tfs_flags:
        cmd += ["--char_num", str(len(ALL_LATIN))]
    if "--max_seq_len" in tfs_flags:
        cmd += ["--max_seq_len", str(eff_max_seq_len)]

    res = subprocess.run(
        cmd,
        cwd=repo_dir,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if res.stdout.strip():
        log(res.stdout.strip())
    if res.returncode != 0:
        raise RuntimeError(
            f"Ошибка при выполнении test_few_shot.py (код {res.returncode}):\n"
            f"--- STDERR ---\n{(res.stderr or '').strip() or '(пусто)'}\n"
            f"--- STDOUT ---\n{(res.stdout or '').strip() or '(пусто)'}"
        )

    candidates = [
        os.path.join(run_res_dir, "svgs_single"),
        os.path.join(res_dir, "0000", "svgs_single"),
    ]
    for c in candidates:
        if os.path.isdir(c) and glob.glob(os.path.join(c, "*.svg")):
            return c
    found_dirs = sorted(glob.glob(os.path.join(res_dir, "*", "svgs_single")))
    for d in found_dirs:
        if glob.glob(os.path.join(d, "*.svg")):
            return d

    raise FileNotFoundError(f"После запуска test_few_shot.py не найдены SVG в {res_dir}.")


# ---------------------------------------------------------------------------
# Этап 6. Индексация, автооценка качества и контактный лист кандидатов
# ---------------------------------------------------------------------------

def discover_candidate_svgs(svgs_dir: str, variant: str = "refined") -> Dict[str, List[Tuple[int, str]]]:
    """
    Находит все SVG-кандидаты в папке svgs_single и группирует их по символу ('A'..'Z', 'a'..'z' / кириллица).
    Параметр variant управляет выбором между _refined.svg и _wo_refine.svg:
      • 'refined'   — по умолчанию (_refined, иначе без суффикса, иначе первый доступный)
      • 'wo_refine' — авторегрессионный вывод до parallel_decoder (_wo_refine, иначе _refined)
      • 'both'      — объединить _refined и _wo_refine (в кэше они уже лежат рядом)
    """
    by_char_suf: Dict[str, Dict[str, List[Tuple[int, str]]]] = {}
    for p in sorted(glob.glob(os.path.join(svgs_dir, "*.svg"))):
        stem = Path(p).stem
        ch: Optional[str] = None
        sample_idx = 0
        suf = ""

        m_syn = re.match(r"^(?:syn|char|out)[_\-](\d{1,3})[_\-](?:sample[_\-]?)?(\d+)(.*)$", stem, re.IGNORECASE)
        if m_syn:
            cid = int(m_syn.group(1))
            sample_idx = int(m_syn.group(2))
            suf = m_syn.group(3)
            if cid in ID_TO_CHAR:
                ch = ID_TO_CHAR[cid]
        else:
            m_num = re.match(r"^(\d{1,3})[_\-](?:sample[_\-]?)?(\d+)(.*)$", stem, re.IGNORECASE)
            if m_num:
                cid = int(m_num.group(1))
                sample_idx = int(m_num.group(2))
                suf = m_num.group(3)
                if cid in ID_TO_CHAR:
                    ch = ID_TO_CHAR[cid]
            else:
                m_chr = re.match(r"^([^\W\d_])[_\-](?:sample[_\-]?)?(\d+)(.*)$", stem)
                if m_chr:
                    ch = m_chr.group(1)
                    sample_idx = int(m_chr.group(2))
                    suf = m_chr.group(3)

        if ch is not None and ch in CHAR_TO_ID:
            by_char_suf.setdefault(ch, {}).setdefault(suf, []).append((sample_idx, p))

    grouped: Dict[str, List[Tuple[int, str]]] = {}
    for ch, suf_map in by_char_suf.items():
        if variant == "both":
            sufs = [s for s in ("_refined", "_wo_refine") if s in suf_map]
            if not sufs:
                sufs = [""] if "" in suf_map else [sorted(suf_map.keys())[0]]
            if len(sufs) == 1:
                grouped[ch] = sorted(suf_map[sufs[0]], key=lambda item: item[0])
            else:
                combined_rows: List[Tuple[int, int, str]] = []
                for order_i, s_key in enumerate(sufs):
                    for s_idx, p in suf_map[s_key]:
                        combined_rows.append((s_idx, order_i, p))
                combined_rows.sort(key=lambda item: (item[0], item[1]))
                grouped[ch] = [(i, p) for i, (_, _, p) in enumerate(combined_rows)]
        elif variant == "wo_refine":
            if "_wo_refine" in suf_map:
                chosen_suf = "_wo_refine"
            elif "" in suf_map:
                chosen_suf = ""
            elif "_refined" in suf_map:
                chosen_suf = "_refined"
            else:
                chosen_suf = sorted(suf_map.keys())[0]
            grouped[ch] = sorted(suf_map[chosen_suf], key=lambda item: item[0])
        else:
            if "_refined" in suf_map:
                chosen_suf = "_refined"
            elif "" in suf_map:
                chosen_suf = ""
            else:
                chosen_suf = sorted(suf_map.keys())[0]
            grouped[ch] = sorted(suf_map[chosen_suf], key=lambda item: item[0])
    return grouped


def _count_svg_path_commands(svg_path: str) -> int:
    """Подсчитывает число SVG-команд (M/L/C/...) внутри атрибута d для быстрой диагностики."""
    try:
        raw = open(svg_path, "r", encoding="utf-8", errors="ignore").read()
        m_list = re.findall(r'\bd="([^"]*)"', raw)
        if not m_list:
            return 0
        return sum(len(re.findall(r"[MLHVCSQTAZmlhvcsqtaz]", d)) for d in m_list)
    except Exception:
        return 0


def _segments_properly_intersect(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    p3: Tuple[float, float],
    p4: Tuple[float, float],
    eps: float = 1e-4,
) -> bool:
    """Проверяет строгое пересечение двух отрезков (без касания в общих вершинах)."""
    def _orient(a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float]) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    if max(p1[0], p2[0]) < min(p3[0], p4[0]) - eps or max(p3[0], p4[0]) < min(p1[0], p2[0]) - eps:
        return False
    if max(p1[1], p2[1]) < min(p3[1], p4[1]) - eps or max(p3[1], p4[1]) < min(p1[1], p2[1]) - eps:
        return False
    o1 = _orient(p1, p2, p3)
    o2 = _orient(p1, p2, p4)
    o3 = _orient(p3, p4, p1)
    o4 = _orient(p3, p4, p2)
    return (o1 * o2 < -eps) and (o3 * o4 < -eps)


def _analyze_svg_quality(svg_path: str) -> Dict[str, object]:
    """
    Pure-Python диагностика SVG-кандидата от DeepVecFont-v2:
      • tail_repeat: сколько последних команд подряд застряли в одной точке (типичный симптом
        недорисованного контура без EOS, когда неявное замыкание режет букву по диагонали «бабочкой»);
      • closing_intersects: пересекает ли замыкающий отрезок другие сегменты контура;
      • is_flat: пустой или сплюснутый в линию контур;
      • is_broken: суммарный признак бракованного/застрявшего кандидата.
    """
    info: Dict[str, object] = {
        "cmd_count": 0,
        "tail_repeat": 0,
        "width": 0.0,
        "height": 0.0,
        "is_flat": True,
        "closing_intersects": False,
        "is_broken": True,
    }
    try:
        raw = open(svg_path, "r", encoding="utf-8", errors="ignore").read()
        d_list = re.findall(r'\bd="([^"]*)"', raw)
        if not d_list:
            return info
        num_re = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
        tok_re = re.compile(r"([MLHVCSQTAZmlhvcsqtaz])([^MLHVCSQTAZmlhvcsqtaz]*)")

        all_pts: List[Tuple[float, float]] = []
        subpaths: List[List[Tuple[float, float]]] = []
        total_cmds = 0
        raw_end_pts: List[Tuple[float, float]] = []

        for d in d_list:
            cur = (0.0, 0.0)
            start = (0.0, 0.0)
            cur_sub: List[Tuple[float, float]] = []
            for m in tok_re.finditer(d):
                cmd = m.group(1)
                nums = [float(x) for x in num_re.findall(m.group(2))]
                total_cmds += 1
                cu = cmd.upper()
                is_rel = cmd != cu
                if cu == "Z":
                    if cur_sub:
                        subpaths.append(cur_sub)
                        cur_sub = []
                    cur = start
                    continue
                if cu in ("M", "L", "T") and len(nums) >= 2:
                    step = 2
                    for j in range(0, len(nums) - 1, step):
                        nx, ny = nums[j], nums[j + 1]
                        if is_rel:
                            nx, ny = cur[0] + nx, cur[1] + ny
                        cur = (nx, ny)
                        raw_end_pts.append(cur)
                        all_pts.append(cur)
                        if cu == "M" and j == 0:
                            if cur_sub:
                                subpaths.append(cur_sub)
                            start = cur
                            cur_sub = [cur]
                        else:
                            if not cur_sub:
                                start = cur
                            cur_sub.append(cur)
                elif cu == "C" and len(nums) >= 6:
                    for j in range(0, len(nums) - 5, 6):
                        nx, ny = nums[j + 4], nums[j + 5]
                        if is_rel:
                            nx, ny = cur[0] + nx, cur[1] + ny
                        cur = (nx, ny)
                        raw_end_pts.append(cur)
                        all_pts.append(cur)
                        if not cur_sub:
                            start = cur
                        cur_sub.append(cur)
                elif cu == "Q" and len(nums) >= 4:
                    for j in range(0, len(nums) - 3, 4):
                        nx, ny = nums[j + 2], nums[j + 3]
                        if is_rel:
                            nx, ny = cur[0] + nx, cur[1] + ny
                        cur = (nx, ny)
                        raw_end_pts.append(cur)
                        all_pts.append(cur)
                        if not cur_sub:
                            start = cur
                        cur_sub.append(cur)
                elif cu == "S" and len(nums) >= 4:
                    for j in range(0, len(nums) - 3, 4):
                        nx, ny = nums[j + 2], nums[j + 3]
                        if is_rel:
                            nx, ny = cur[0] + nx, cur[1] + ny
                        cur = (nx, ny)
                        raw_end_pts.append(cur)
                        all_pts.append(cur)
                        if not cur_sub:
                            start = cur
                        cur_sub.append(cur)
                elif cu == "H" and nums:
                    nx = (cur[0] + nums[-1]) if is_rel else nums[-1]
                    cur = (nx, cur[1])
                    raw_end_pts.append(cur)
                    all_pts.append(cur)
                    cur_sub.append(cur)
                elif cu == "V" and nums:
                    ny = (cur[1] + nums[-1]) if is_rel else nums[-1]
                    cur = (cur[0], ny)
                    raw_end_pts.append(cur)
                    all_pts.append(cur)
                    cur_sub.append(cur)
            if cur_sub:
                subpaths.append(cur_sub)

        if not all_pts or total_cmds == 0:
            return info

        tail_repeat = 1
        last_pt = raw_end_pts[-1]
        for i in range(len(raw_end_pts) - 2, -1, -1):
            px, py = raw_end_pts[i]
            if math.hypot(px - last_pt[0], py - last_pt[1]) <= 0.06:
                tail_repeat += 1
            else:
                break

        xs = [p[0] for p in all_pts]
        ys = [p[1] for p in all_pts]
        width = max(xs) - min(xs)
        height = max(ys) - min(ys)
        is_flat = bool(height < 3.5 or width < 1.2)

        closing_intersects = False
        for sp in subpaths:
            # Убираем дубликаты подряд (застрявший хвост)
            pts: List[Tuple[float, float]] = [sp[0]]
            for p in sp[1:]:
                if math.hypot(p[0] - pts[-1][0], p[1] - pts[-1][1]) > 0.05:
                    pts.append(p)
            if len(pts) < 4:
                continue
            p_start = pts[0]
            p_end = pts[-1]
            if math.hypot(p_end[0] - p_start[0], p_end[1] - p_start[1]) <= 0.25:
                continue
            # Проверяем пересечение замыкающей линии (p_end -> p_start) со всеми несмежными сегментами
            for si in range(1, len(pts) - 2):
                a, b = pts[si], pts[si + 1]
                if _segments_properly_intersect(p_end, p_start, a, b):
                    closing_intersects = True
                    break
            if closing_intersects:
                break

        # Проверяем также самопересечение основных сегментов (ловит «бабочку» даже до замыкания)
        is_broken = bool(is_flat or closing_intersects or (tail_repeat >= 18 and height < 10.5))
        info.update(
            {
                "cmd_count": total_cmds,
                "tail_repeat": tail_repeat,
                "width": round(width, 2),
                "height": round(height, 2),
                "is_flat": is_flat,
                "closing_intersects": closing_intersects,
                "is_broken": is_broken,
            }
        )
        return info
    except Exception:
        return info


def _connected_component_count(mask_bool: np.ndarray) -> int:
    """Pure-NumPy / SciPy подсчёт 8-связных компонентов (fallback на простой BFS)."""
    try:
        from scipy.ndimage import label  # type: ignore

        _, n = label(mask_bool, structure=np.ones((3, 3), dtype=int))
        return int(n)
    except Exception:
        h, w = mask_bool.shape
        visited = np.zeros_like(mask_bool, dtype=bool)
        count = 0
        for r in range(h):
            for c in range(w):
                if mask_bool[r, c] and not visited[r, c]:
                    count += 1
                    stack = [(r, c)]
                    visited[r, c] = True
                    while stack:
                        cr, cc = stack.pop()
                        for dr in (-1, 0, 1):
                            for dc in (-1, 0, 1):
                                nr, nc = cr + dr, cc + dc
                                if 0 <= nr < h and 0 <= nc < w and mask_bool[nr, nc] and not visited[nr, nc]:
                                    visited[nr, nc] = True
                                    stack.append((nr, nc))
        return count


def _expected_component_count(ch: str) -> int:
    return 2 if ch in {"i", "j"} else 1


def _expected_aspect_range(ch: str) -> Tuple[float, float]:
    """Примерный допустимый диапазон отношения width/height для латинских букв."""
    if ch in {"I", "i", "l", "j"}:
        return (0.12, 0.70)
    if ch in {"M", "W", "m", "w"}:
        return (0.72, 1.48)
    if ch.isupper():
        return (0.45, 1.15)
    return (0.38, 1.12)


def measure_reference_ink_density(ref_png_paths: Sequence[str]) -> float:
    """Измеряет медианную плотность штриха по реальным эталонным буквам пользователя."""
    densities = []
    for p in ref_png_paths:
        if not os.path.isfile(p):
            continue
        arr = np.asarray(Image.open(p).convert("L"), dtype=np.uint8)
        ink = arr < 180
        if not np.any(ink):
            continue
        ys, xs = np.where(ink)
        box = ink[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        if box.size > 0:
            densities.append(float(np.mean(box)))
    return float(np.median(densities)) if densities else 0.28


def score_and_select_candidates(
    grouped_svgs: Dict[str, List[Tuple[int, str]]],
    missing_chars: Sequence[str],
    ref_ink_density: float,
    overrides: Dict[str, int],
    fill_rule: str = "nonzero",
) -> Tuple[Dict[str, int], Dict[str, Dict[int, float]], Dict[str, np.ndarray]]:
    """
    Оценивает каждый SVG-кандидат для каждой отсутствующей буквы.
    Комбинирует:
      • валидность и плотность заливки (близость к эталонным буквам)
      • чистоту связных компонентов (штраф за отвалившиеся брызги/осколки)
      • пропорции (aspect ratio) для конкретной буквы
      • консенсус с остальными сэмплами (IoU-близость к медианной маске — отсеивает выбросы)
    Возвращает:
      • selected: {char: sample_idx}
      • scores:   {char: {sample_idx: score_0_100}}
      • masks_cache: {svg_path: gray_96x96}
    """
    selected: Dict[str, int] = {}
    scores: Dict[str, Dict[int, float]] = {}
    masks_cache: Dict[str, np.ndarray] = {}

    for ch in missing_chars:
        items = grouped_svgs.get(ch, [])
        if not items:
            continue

        rendered: List[Tuple[int, str, np.ndarray, np.ndarray]] = []
        for s_idx, svg_p in items:
            try:
                gray = render_svg_to_gray(svg_p, size=96, fill_rule=fill_rule)
            except Exception as exc:
                log(f"      [пропуск] Не удалось прочитать SVG {os.path.basename(svg_p)}: {exc}")
                gray = np.full((96, 96), 255, dtype=np.uint8)
            masks_cache[svg_p] = gray
            ink = gray < 180
            rendered.append((s_idx, svg_p, gray, ink))

        # Консенсус-маска: пиксели, где хотя бы 40% непустых кандидатов имеют краску
        non_empty = [ink for _, _, _, ink in rendered if np.sum(ink) > 15]
        if len(non_empty) >= 3:
            stack = np.stack([m.astype(np.float32) for m in non_empty], axis=0)
            consensus = np.mean(stack, axis=0) >= 0.40
        else:
            consensus = None

        exp_cc = _expected_component_count(ch)
        a_min, a_max = _expected_aspect_range(ch)
        ch_scores: Dict[int, float] = {}

        for s_idx, svg_p, _, ink in rendered:
            px_count = int(np.sum(ink))
            if px_count < 15 or px_count > (96 * 96 * 0.85):
                ch_scores[s_idx] = 0.0
                continue

            ys, xs = np.where(ink)
            bw = int(xs.max() - xs.min() + 1)
            bh = int(ys.max() - ys.min() + 1)
            bbox_area = max(1, bw * bh)
            box_density = px_count / float(bbox_area)
            aspect = bw / float(max(bh, 1))

            # 1) Совпадение плотности штриха с эталонами (0..30 баллов)
            dens_diff = abs(box_density - ref_ink_density)
            s_density = max(0.0, 30.0 * (1.0 - dens_diff / max(0.28, ref_ink_density)))

            # 2) Чистота связных компонентов (0..25 баллов)
            cc = _connected_component_count(ink)
            if cc == exp_cc:
                s_cc = 25.0
            else:
                s_cc = max(0.0, 25.0 - 8.5 * abs(cc - exp_cc))

            # 3) Пропорции буквы (0..15 баллов)
            if a_min <= aspect <= a_max:
                s_aspect = 15.0
            else:
                dist = min(abs(aspect - a_min), abs(aspect - a_max))
                s_aspect = max(0.0, 15.0 * (1.0 - dist / 0.45))

            # 4) Заполнение полезной высоты (не крошечная точка) (0..10 баллов)
            s_size = min(10.0, (bh / 54.0) * 10.0)

            # 5) Консенсус IoU с остальными сэмплами (0..20 баллов)
            if consensus is not None and np.any(consensus):
                inter = float(np.sum(ink & consensus))
                union = float(np.sum(ink | consensus))
                iou = inter / max(union, 1.0)
                s_cons = 20.0 * iou
            else:
                s_cons = 10.0

            q_info = _analyze_svg_quality(svg_p)
            score_val = s_density + s_cc + s_aspect + s_size + s_cons
            if q_info["is_flat"]:
                score_val = min(score_val, 5.0)
            elif q_info["closing_intersects"]:
                score_val = max(0.0, score_val - 45.0)
            elif q_info["is_broken"]:
                score_val = max(0.0, score_val - 25.0)
            ch_scores[s_idx] = round(score_val, 1)

        scores[ch] = ch_scores
        available_idxs = {s_idx for s_idx, _ in items}
        if ch in overrides and overrides[ch] in available_idxs:
            selected[ch] = overrides[ch]
        else:
            best_idx = max(ch_scores.items(), key=lambda kv: kv[1])[0]
            selected[ch] = best_idx

    return selected, scores, masks_cache


def save_candidates_preview(
    grouped_svgs: Dict[str, List[Tuple[int, str]]],
    missing_chars: Sequence[str],
    selected: Dict[str, int],
    scores: Dict[str, Dict[int, float]],
    masks_cache: Dict[str, np.ndarray],
    out_png_path: str,
    fill_rule: str = "nonzero",
) -> None:
    """Строит контактный лист PNG со всеми сгенерированными кандидатами для ручной проверки."""
    active_chars = [ch for ch in missing_chars if grouped_svgs.get(ch)]
    if not active_chars:
        return

    max_cols = max(len(grouped_svgs[ch]) for ch in active_chars)
    cell = 92
    label_w = 56
    pad = 8
    header_h = 34
    img_w = label_w + max_cols * (cell + pad) + pad
    img_h = header_h + len(active_chars) * (cell + 22 + pad) + pad

    sheet = Image.new("RGB", (img_w, img_h), (247, 244, 238))
    draw = ImageDraw.Draw(sheet)
    font = _load_ui_font(13)
    font_glyph = _load_ui_font(18)

    draw.text(
        (pad, 9),
        f"DeepVecFont-v2 ({ACTIVE_SCRIPT}, {len(ALL_LATIN)} букв) | зелёная рамка = выбранный | --pick или --interactive",
        fill=(28, 25, 23),
        font=font,
    )

    for row_i, ch in enumerate(active_chars):
        y = header_h + row_i * (cell + 22 + pad) + pad
        draw.text((pad + 10, y + cell // 2 - 12), f"{ch}", fill=(28, 25, 23), font=font_glyph)
        draw.text((pad + 4, y + cell // 2 + 12), f"id:{CHAR_TO_ID[ch]}", fill=(120, 113, 108), font=font)

        for col_i, (s_idx, svg_p) in enumerate(grouped_svgs[ch]):
            x = label_w + col_i * (cell + pad)
            gray = render_svg_to_gray(svg_p, size=96, fill_rule=fill_rule, auto_fit=True)
            thumb = Image.fromarray(gray, mode="L").resize((cell - 8, cell - 8), Image.Resampling.LANCZOS).convert("RGB")
            sheet.paste(thumb, (x + 4, y + 4))

            is_sel = selected.get(ch) == s_idx
            border_color = (22, 163, 74) if is_sel else (216, 208, 195)
            border_w = 3 if is_sel else 1
            draw.rectangle([x, y, x + cell, y + cell], outline=border_color, width=border_w)
            sc = scores.get(ch, {}).get(s_idx, 0.0)
            caption = f"#{s_idx} ({sc:.0f})" + (" *" if is_sel else "")
            draw.text((x + 4, y + cell + 4), caption, fill=(22, 101, 52) if is_sel else (87, 83, 78), font=font)

    sheet.save(out_png_path)


def save_specimen_preview(font_path: str, out_png_path: str, title: str = "") -> None:
    """Рендерит итоговый лист образца шрифта (активный алфавит + существующие цифры/знаки из шрифта)."""
    from fontTools.ttLib import TTFont

    tt = TTFont(font_path)
    cmap = tt.getBestCmap() or {}
    tt.close()

    present_upper = "".join(c for c in LATIN_UPPER if ord(c) in cmap)
    present_lower = "".join(c for c in LATIN_LOWER if ord(c) in cmap)
    present_digits = "".join(c for c in string.digits if ord(c) in cmap)
    punct_pool = ".,:;!?-()[]{}\"'/&+=*%"
    present_punct = "".join(c for c in punct_pool if ord(c) in cmap)

    lines = [
        (title or os.path.basename(font_path), 18, False),
        (" ".join(present_upper), 42, True),
        (" ".join(present_lower), 38, True),
    ]
    if present_digits or present_punct:
        lines.append((f"{' '.join(present_digits)}   {' '.join(present_punct)}".strip(), 34, True))
    lines.append((ACTIVE_SPECIMEN_UPPER, 22, True))
    lines.append((ACTIVE_SPECIMEN_LOWER, 22, True))

    w, h = 1360, 440
    img = Image.new("RGB", (w, h), (247, 244, 238))
    draw = ImageDraw.Draw(img)
    default_font = _load_ui_font(18)
    y = 32
    for text, px, use_custom in lines:
        if not text:
            continue
        fnt = ImageFont.truetype(font_path, px) if use_custom else default_font
        draw.text((48, y), text, fill=(28, 25, 23), font=fnt)
        y += px + 26
    img.save(out_png_path)


# ---------------------------------------------------------------------------
# Этап 7. Сборка итогового шрифта .ttf / .otf чисто на fontTools
# ---------------------------------------------------------------------------

def _svg_to_font_contours(
    svg_path: str,
    target_bottom_y: float,
    target_height: float,
    target_lsb: float,
    outer_ccw: bool,
) -> Tuple[List[List[Tuple]], int]:
    """
    Читает SVG от DeepVecFont-v2, переворачивает ось Y в координаты шрифта,
    масштабирует по целевой высоте/базовой линии и нормализует направление обхода контуров.
    Возвращает (contours, advance_width).
    """
    cs, _ = parse_svg_contours(svg_path)
    bb = contours_bbox(cs)
    if bb is None:
        return [], 400
    x0, y0, x1, y1 = bb
    bw = max(x1 - x0, 1e-3)
    bh = max(y1 - y0, 1e-3)
    sc = target_height / bh

    transformed = []
    for c in cs:
        nc = []
        for op in c:
            k = op[0]
            if k in ("M", "L"):
                nx = (op[1][0] - x0) * sc + target_lsb
                ny = (y1 - op[1][1]) * sc + target_bottom_y
                nc.append((k, (nx, ny)))
            elif k == "C":
                pts = [
                    ((p[0] - x0) * sc + target_lsb, (y1 - p[1]) * sc + target_bottom_y)
                    for p in op[1:]
                ]
                nc.append(("C", pts[0], pts[1], pts[2]))
            elif k == "Z":
                nc.append(("Z",))
        transformed.append(nc)

    transformed = normalize_winding(transformed, outer_ccw=outer_ccw)
    adv = int(round(max(180.0, bw * sc + target_lsb * 2.0)))
    return transformed, adv


# Пары омоглифов «латиница -> кириллица» для опционального --homoglyphs
CYRILLIC_HOMOGLYPHS_STRICT: Tuple[Tuple[str, str], ...] = (
    # Заглавные (11)
    ("A", "А"), ("B", "В"), ("E", "Е"), ("K", "К"), ("M", "М"),
    ("H", "Н"), ("O", "О"), ("P", "Р"), ("C", "С"), ("T", "Т"), ("X", "Х"),
    # Строчные (7)
    ("a", "а"), ("e", "е"), ("o", "о"), ("p", "р"), ("c", "с"), ("y", "у"), ("x", "х"),
)
CYRILLIC_HOMOGLYPHS_EXTENDED: Tuple[Tuple[str, str], ...] = CYRILLIC_HOMOGLYPHS_STRICT + (
    # Расширенные совпадения (использовать с осмотрительностью — зависят от начертания)
    ("k", "к"), ("Ë", "Ё"), ("ë", "ё"),
    ("I", "І"), ("i", "і"), ("Ï", "Ї"), ("ï", "ї"),
    ("J", "Ј"), ("j", "ј"), ("S", "Ѕ"), ("s", "ѕ"),
)


def get_homoglyph_pairs(mode: str) -> List[Tuple[str, str]]:
    """Возвращает список пар (латиница, кириллица) для выбранного режима --homoglyphs."""
    m = (mode or "none").strip().lower()
    if m == "strict":
        return list(CYRILLIC_HOMOGLYPHS_STRICT)
    if m == "extended":
        return list(CYRILLIC_HOMOGLYPHS_EXTENDED)
    return []


def _apply_homoglyphs_in_memory(
    glyph_order: List[str],
    cmap: Dict[int, str],
    built_glyphs: Dict[str, object],
    metrics: Dict[str, Tuple[int, int]],
    mode: str = "none",
    overwrite: bool = False,
) -> List[Tuple[str, str]]:
    """
    Копирует существующие латинские глифы в отдельные кириллические ячейки Unicode (cmap),
    не трогая исходные латинские глифы и их кодовые точки.
    Возвращает список реально добавленных/обновлённых пар (src_char, dst_char).
    """
    pairs = get_homoglyph_pairs(mode)
    if not pairs:
        return []

    order_set = set(glyph_order)
    applied: List[Tuple[str, str]] = []
    for src_ch, dst_ch in pairs:
        src_cp = ord(src_ch)
        dst_cp = ord(dst_ch)
        src_gn = cmap.get(src_cp)
        if not src_gn or src_gn not in built_glyphs:
            continue

        existing_dst_gn = cmap.get(dst_cp)
        if existing_dst_gn and existing_dst_gn in built_glyphs and not overwrite:
            continue

        # Никогда не перезаписываем сам исходный латинский глиф, даже если cmap делил имя
        if existing_dst_gn and existing_dst_gn in built_glyphs and existing_dst_gn != src_gn:
            dst_gn = existing_dst_gn
        else:
            base_gn = f"uni{dst_cp:04X}"
            dst_gn = base_gn
            suffix = 1
            while dst_gn in order_set:
                dst_gn = f"{base_gn}_{suffix}"
                suffix += 1
            glyph_order.append(dst_gn)
            order_set.add(dst_gn)
            cmap[dst_cp] = dst_gn

        built_glyphs[dst_gn] = copy.deepcopy(built_glyphs[src_gn])
        if src_gn in metrics:
            metrics[dst_gn] = metrics[src_gn]
        applied.append((src_ch, dst_ch))

    return applied


def assemble_final_font(
    output_path: str,
    family_name: str,
    source_type: str,
    source_font_path: Optional[str],
    real_letters_png: Dict[str, str],
    grouped_svgs: Dict[str, List[Tuple[int, str]]],
    selected_samples: Dict[str, int],
    potrace_bin: str,
    blur_radius: float = 0.0,
    svg_overrides: Optional[Dict[str, str]] = None,
    homoglyphs_mode: str = "none",
    homoglyphs_overwrite: bool = False,
    extra_svgs_cp: Optional[Dict[int, str]] = None,
) -> Tuple[int, int, int]:
    """
    Собирает финальный .ttf (Cu2QuPen) или .otf (T2CharStringPen) через fontTools.
    Правила:
      • Все оригинальные глифы входного шрифта (включая цифры, пунктуацию и др.) сохраняются как есть.
      • Отсутствующие буквы активного алфавита добавляются из выбранных SVG DeepVecFont-v2.
      • Любая буква из svg_overrides (включая уже существующую оригинальную!) заменяется на выбранный SVG.
      • Цифры и знаки препинания НЕ генерируются, если их не было во входных данных.
    Возвращает (preserved_alpha, generated_alpha, preserved_other).
    """
    from fontTools.fontBuilder import FontBuilder
    from fontTools.pens.recordingPen import DecomposingRecordingPen
    from fontTools.pens.boundsPen import BoundsPen
    from fontTools.pens.cu2quPen import Cu2QuPen
    from fontTools.pens.t2CharStringPen import T2CharStringPen
    from fontTools.pens.transformPen import TransformPen
    from fontTools.pens.ttGlyphPen import TTGlyphPen
    from fontTools.ttLib import TTFont

    is_otf = os.path.splitext(output_path)[1].lower() == ".otf"
    outer_ccw = is_otf  # CFF: внешние CCW, TTF: внешние CW

    upm = 1000
    ascent = 820
    descent = -220
    cap_h = 700.0
    x_h = 500.0
    cap_base_y = 0.0
    lsb_default = 52.0

    # Итоговые записи: glyph_name -> (advance_width, lsb, draw_fn)
    glyph_order: List[str] = [".notdef", "space"]
    cmap: Dict[int, str] = {32: "space"}
    metrics: Dict[str, Tuple[int, int]] = {".notdef": (500, 0), "space": (320, 0)}
    built_glyphs: Dict[str, object] = {}

    def _sanitize_gname(raw_name: str, cp: int, used: set) -> str:
        clean = re.sub(r"[^A-Za-z0-9._]", "", raw_name or "")
        if not clean or clean[0].isdigit() or clean in used or len(clean) > 63:
            clean = f"u{cp:04X}"
        if clean in used:
            n = 1
            while f"{clean}_{n}" in used:
                n += 1
            clean = f"{clean}_{n}"
        return clean

    def make_empty_glyph():
        if is_otf:
            return T2CharStringPen(500, None).getCharString()
        return TTGlyphPen(None).glyph()

    def make_notdef_glyph():
        if is_otf:
            pen = T2CharStringPen(500, None)
            # Внешний CCW, внутренний CW для CFF
            pen.moveTo((50, 0)); pen.lineTo((450, 0)); pen.lineTo((450, 700)); pen.lineTo((50, 700)); pen.closePath()
            pen.moveTo((100, 50)); pen.lineTo((100, 650)); pen.lineTo((400, 650)); pen.lineTo((400, 50)); pen.closePath()
            return pen.getCharString()
        tt_pen = TTGlyphPen(None)
        # Внешний CW, внутренний CCW для TrueType
        tt_pen.moveTo((50, 0)); tt_pen.lineTo((50, 700)); tt_pen.lineTo((450, 700)); tt_pen.lineTo((450, 0)); tt_pen.closePath()
        tt_pen.moveTo((100, 50)); tt_pen.lineTo((400, 50)); tt_pen.lineTo((400, 650)); tt_pen.lineTo((100, 650)); tt_pen.closePath()
        return tt_pen.glyph()

    built_glyphs[".notdef"] = make_notdef_glyph()
    built_glyphs["space"] = make_empty_glyph()

    preserved_latin = 0
    generated_latin = 0
    preserved_other = 0
    existing_latin_cps = set()

    def build_from_contours(contours: List[List[Tuple]], adv: int):
        if is_otf:
            pen = T2CharStringPen(adv, None)
            draw_contours_to_pen(contours, pen)
            return pen.getCharString()
        tt_pen = TTGlyphPen(None)
        q_pen = Cu2QuPen(tt_pen, max_err=1.0, reverse_direction=False)
        draw_contours_to_pen(contours, q_pen)
        return tt_pen.glyph()

    # 1) Перенос всех оригинальных глифов из входного шрифта
    if source_type == "font" and source_font_path:
        src = TTFont(source_font_path)
        src_upm = float(src["head"].unitsPerEm)
        sc = float(upm) / src_upm
        src_cmap = src.getBestCmap() or {}
        src_gset = src.getGlyphSet()
        src_hmtx = src["hmtx"]

        src_is_ttf = "glyf" in src

        # Измеряем реальные высоты и базовую линию заглавных и строчных букв из исходного шрифта
        cap_samples, x_samples, base_samples = [], [], []
        for ch in LATIN_UPPER:
            cp = ord(ch)
            if cp in src_cmap and src_cmap[cp] in src_gset:
                bp = BoundsPen(src_gset)
                src_gset[src_cmap[cp]].draw(bp)
                if bp.bounds:
                    cap_samples.append((bp.bounds[3] - bp.bounds[1]) * sc)
                    base_samples.append(bp.bounds[1] * sc)
        x_sample_pool = [c for c in LATIN_LOWER if c not in ACTIVE_ASCENDERS and c not in ACTIVE_DESCENDERS and c not in ACTIVE_TALL_LOWER] or list(LATIN_LOWER)
        for ch in x_sample_pool:
            cp = ord(ch)
            if cp in src_cmap and src_cmap[cp] in src_gset:
                bp = BoundsPen(src_gset)
                src_gset[src_cmap[cp]].draw(bp)
                if bp.bounds:
                    x_samples.append((bp.bounds[3] - bp.bounds[1]) * sc)
        if cap_samples:
            cap_h = float(np.median(cap_samples))
        if x_samples:
            x_h = float(np.median(x_samples))
        if base_samples:
            cap_base_y = float(np.median(base_samples))
        ascent = max(820, int(round((cap_base_y + cap_h) * 1.18)))
        descent = min(-220, int(round(cap_base_y - cap_h * 0.30)))

        # Переносим каждый непустой Unicode-символ (кроме пробела, который уже добавлен)
        seen_names = {".notdef", "space"}
        for cp, src_gn in sorted(src_cmap.items()):
            # Отсеиваем невалидные Unicode-коды, из-за которых Windows Font Viewer отклоняет cmap
            if cp < 0x20 or cp == 32 or cp in (0xFFFE, 0xFFFF) or 0xD800 <= cp <= 0xDFFF or cp > 0x10FFFF:
                continue
            if src_gn not in src_gset:
                continue
            bp = BoundsPen(src_gset)
            src_gset[src_gn].draw(bp)
            if bp.bounds is None:
                continue

            rec = DecomposingRecordingPen(src_gset)
            src_gset[src_gn].draw(rec)
            adv = int(max(120, min(65535, round(src_hmtx[src_gn][0] * sc))))
            lsb = int(max(-32768, min(32767, round(src_hmtx[src_gn][1] * sc))))

            gname = _sanitize_gname(src_gn, cp, seen_names)
            seen_names.add(gname)

            if is_otf:
                from fontTools.pens.qu2cuPen import Qu2CuPen
                from fontTools.pens.reverseContourPen import ReverseContourPen

                pen = T2CharStringPen(adv, None)
                cu_target = ReverseContourPen(pen) if src_is_ttf else pen
                cu_pen = Qu2CuPen(cu_target, max_err=1.0, all_cubic=True)
                rec.replay(TransformPen(cu_pen, (sc, 0, 0, sc, 0, 0)))
                built_glyphs[gname] = pen.getCharString()
            else:
                tt_pen = TTGlyphPen(None)
                q_pen = Cu2QuPen(tt_pen, max_err=1.0, reverse_direction=not src_is_ttf)
                rec.replay(TransformPen(q_pen, (sc, 0, 0, sc, 0, 0)))
                built_glyphs[gname] = tt_pen.glyph()

            glyph_order.append(gname)
            cmap[cp] = gname
            metrics[gname] = (adv, lsb)

            if cp in {ord(c) for c in ALL_LATIN}:
                existing_latin_cps.add(cp)
                preserved_latin += 1
            else:
                preserved_other += 1

        src.close()

    # 2) Перенос реальных извлечённых букв (для режима изображений)
    else:
        for ch in ALL_LATIN:
            if ch not in real_letters_png:
                continue
            cs, _ = vectorize_png_to_contours(real_letters_png[ch], potrace_bin, turdsize=10, blur_radius=blur_radius)
            bb = contours_bbox(cs)
            if bb is None:
                continue
            x0, y0, x1, y1 = bb
            bw, bh = max(x1 - x0, 1e-3), max(y1 - y0, 1e-3)
            target_h = (
                cap_h if ch.isupper()
                else (cap_h * 0.96 if ch in ACTIVE_ASCENDERS
                      else (cap_h * 0.90 if ch in ACTIVE_DESCENDERS else (cap_h * 0.90 if ch in ACTIVE_TALL_LOWER else x_h)))
            )
            bottom_y = -cap_h * 0.22 if ch in ACTIVE_DESCENDERS else 0.0
            sc = target_h / bh

            transformed = []
            for c in cs:
                nc = []
                for op in c:
                    k = op[0]
                    if k in ("M", "L"):
                        nc.append((k, ((op[1][0] - x0) * sc + lsb_default, (y1 - op[1][1]) * sc + bottom_y)))
                    elif k == "C":
                        nc.append(("C", *[((p[0] - x0) * sc + lsb_default, (y1 - p[1]) * sc + bottom_y) for p in op[1:]]))
                    elif k == "Z":
                        nc.append(("Z",))
                transformed.append(nc)

            transformed = normalize_winding(transformed, outer_ccw=outer_ccw)
            adv = int(round(max(200.0, bw * sc + lsb_default * 2.0)))
            gname = ch if ch.isascii() else f"uni{ord(ch):04X}"
            glyph_order.append(gname)
            cmap[ord(ch)] = gname
            built_glyphs[gname] = build_from_contours(transformed, adv)
            metrics[gname] = (adv, int(lsb_default))
            existing_latin_cps.add(ord(ch))
            preserved_latin += 1

    # 3) Добавление сгенерированных DeepVecFont-v2 букв и интерактивная замена (включая оригинальные!)
    ov_map = {ch: p for ch, p in (svg_overrides or {}).items() if ch in CHAR_TO_ID and p and os.path.isfile(p)}
    replaced_orig_count = 0

    for ch in ALL_LATIN:
        cp = ord(ch)
        is_override = ch in ov_map
        if cp in existing_latin_cps and not is_override:
            continue

        if is_override:
            svg_path = ov_map[ch]
        else:
            if ch not in selected_samples or ch not in grouped_svgs:
                continue
            chosen_idx = selected_samples[ch]
            svg_map = dict(grouped_svgs[ch])
            svg_path = svg_map.get(chosen_idx)
            if not svg_path or not os.path.isfile(svg_path):
                continue

        if ch.isupper():
            t_h, b_y = cap_h, cap_base_y
        elif ch in ACTIVE_DESCENDERS:
            t_h = cap_h * 0.92 if ch == "j" else (x_h + cap_h * 0.24)
            b_y = cap_base_y - cap_h * 0.24
        elif ch in ACTIVE_ASCENDERS:
            t_h, b_y = cap_h * 0.98, cap_base_y
        elif ch in ACTIVE_TALL_LOWER:
            t_h, b_y = cap_h * 0.90, cap_base_y
        else:
            t_h, b_y = x_h, cap_base_y

        contours, adv = _svg_to_font_contours(svg_path, b_y, t_h, lsb_default, outer_ccw=outer_ccw)
        if not contours:
            continue

        if cp in cmap and cmap[cp] in built_glyphs:
            # Перезаписываем существующий (оригинальный) глиф на месте без создания дубликатов
            gname = cmap[cp]
            if cp in existing_latin_cps:
                replaced_orig_count += 1
        else:
            cand_gn = ch if ch.isascii() else f"uni{cp:04X}"
            gname = cand_gn if cand_gn not in set(glyph_order) else f"uni{cp:04X}"
            if gname in set(glyph_order):
                n_s = 1
                while f"{gname}_{n_s}" in set(glyph_order):
                    n_s += 1
                gname = f"{gname}_{n_s}"
            glyph_order.append(gname)
            cmap[cp] = gname

        built_glyphs[gname] = build_from_contours(contours, adv)
        metrics[gname] = (adv, int(lsb_default))
        generated_latin += 1

    if replaced_orig_count > 0:
        preserved_latin = max(0, preserved_latin - replaced_orig_count)

    # 3.4) Дополнительные Unicode-SVG вне активного алфавита (при сборке из папки без base_font.ttf)
    if extra_svgs_cp:
        for cp_x in sorted(extra_svgs_cp.keys()):
            svg_x = extra_svgs_cp[cp_x]
            if not svg_x or not os.path.isfile(svg_x):
                continue
            ch_x = chr(cp_x)
            if ch_x in ALL_LATIN and cp_x in cmap:
                continue
            t_h, b_y = cap_h, cap_base_y
            if ch_x.islower():
                if ch_x in ACTIVE_DESCENDERS:
                    t_h = cap_h * 0.92 if ch_x == "j" else (x_h + cap_h * 0.24)
                    b_y = cap_base_y - cap_h * 0.24
                elif ch_x in ACTIVE_ASCENDERS:
                    t_h, b_y = cap_h * 0.98, cap_base_y
                elif ch_x in ACTIVE_TALL_LOWER:
                    t_h, b_y = cap_h * 0.90, cap_base_y
                else:
                    t_h, b_y = x_h, cap_base_y
            contours_x, adv_x = _svg_to_font_contours(svg_x, b_y, t_h, lsb_default, outer_ccw=outer_ccw)
            if not contours_x:
                continue
            if cp_x in cmap and cmap[cp_x] in built_glyphs:
                gname_x = cmap[cp_x]
            else:
                gname_x = ch_x if (ch_x.isascii() and ch_x.isalnum()) else f"uni{cp_x:04X}"
                if gname_x in set(glyph_order):
                    gname_x = f"uni{cp_x:04X}"
                if gname_x in set(glyph_order):
                    n_s = 1
                    while f"{gname_x}_{n_s}" in set(glyph_order):
                        n_s += 1
                    gname_x = f"{gname_x}_{n_s}"
                glyph_order.append(gname_x)
                cmap[cp_x] = gname_x
            built_glyphs[gname_x] = build_from_contours(contours_x, adv_x)
            metrics[gname_x] = (adv_x, int(lsb_default))
            generated_latin += 1

    # 3.5) Опциональное копирование латинских омоглифов в отдельные кириллические ячейки Unicode
    if (homoglyphs_mode or "none").strip().lower() != "none":
        hg_applied = _apply_homoglyphs_in_memory(
            glyph_order=glyph_order,
            cmap=cmap,
            built_glyphs=built_glyphs,
            metrics=metrics,
            mode=homoglyphs_mode,
            overwrite=homoglyphs_overwrite,
        )
        if hg_applied:
            pairs_txt = ", ".join(f"{dst}←{src}" for src, dst in hg_applied)
            log(f"      Омоглифы латиница->кириллица ({homoglyphs_mode}): {len(hg_applied)} ({pairs_txt})")
        else:
            log(f"      Омоглифы ({homoglyphs_mode}): новых совпадений для добавления не найдено.")

    # 4) Финальная упаковка FontBuilder (строгая совместимость с Windows Font Viewer / DirectWrite / OTS)
    clean_family = re.sub(r"[\s_]+", " ", family_name).strip()
    clean_family = "".join(c for c in clean_family if 32 <= ord(c) < 127).strip()
    if not clean_family:
        clean_family = "RestoredFont"
    clean_family = clean_family[:31].strip() or "RestoredFont"
    ps_base = re.sub(r"[^A-Za-z0-9\-]", "", clean_family) or "RestoredFont"
    ps_name = f"{ps_base[:55]}-Regular"

    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)
    fb = FontBuilder(upm, isTTF=not is_otf)
    fb.setupGlyphOrder(glyph_order)
    fb.setupCharacterMap(cmap)
    if is_otf:
        fb.setupCFF(
            psName=ps_name,
            fontInfo={"FullName": f"{clean_family} Regular", "FamilyName": clean_family},
            charStringsDict=built_glyphs,
            privateDict={},
        )
    else:
        fb.setupGlyf(built_glyphs)

    # Для TrueType выравниваем hmtx.lsb с реальным glyf.xMin и считаем точные вертикальные границы
    global_ymin = float(descent)
    global_ymax = float(ascent)
    if not is_otf:
        glyf_tbl = fb.font["glyf"]
        for gn in glyph_order:
            g_obj = glyf_tbl[gn]
            if getattr(g_obj, "numberOfContours", 0) > 0:
                g_obj.recalcBounds(glyf_tbl)
                adv_cur, _ = metrics.get(gn, (500, 0))
                adv_cur = int(max(0, min(65535, adv_cur)))
                lsb_cur = int(max(-32768, min(32767, int(g_obj.xMin))))
                metrics[gn] = (adv_cur, lsb_cur)
                if g_obj.yMin < global_ymin:
                    global_ymin = float(g_obj.yMin)
                if g_obj.yMax > global_ymax:
                    global_ymax = float(g_obj.yMax)

    win_asc = int(max(ascent, math.ceil(global_ymax), 1))
    win_desc = int(max(abs(descent), math.ceil(max(0.0, -global_ymin)), 1))

    fb.setupHorizontalMetrics(metrics)
    fb.setupHorizontalHeader(ascent=int(ascent), descent=int(descent), lineGap=0)
    fb.setupNameTable(
        {
            "familyName": clean_family,
            "styleName": "Regular",
            "uniqueFontIdentifier": f"1.000;DVF2;{ps_name}",
            "fullName": f"{clean_family} Regular",
            "psName": ps_name,
            "version": "Version 1.000",
        }
    )
    fb.setupOS2(
        version=4,
        achVendID="DVF2",
        usWeightClass=400,
        usWidthClass=5,
        fsType=0,
        fsSelection=0x0040,  # REGULAR
        sTypoAscender=int(ascent),
        sTypoDescender=int(descent),
        sTypoLineGap=0,
        usWinAscent=win_asc,
        usWinDescent=win_desc,
        sxHeight=int(round(x_h)),
        sCapHeight=int(round(cap_h)),
        ulUnicodeRange1=1,     # Basic Latin
        ulCodePageRange1=1,    # Latin 1 (Windows-1252)
    )
    fb.setupPost()

    # Устанавливаем канонические флаги head и пересчитываем диапазоны OS/2
    fb.font["head"].flags = 0x000B  # baseline y=0, lsb x=0, integer ppem
    fb.font["head"].macStyle = 0
    os2 = fb.font["OS/2"]
    for method_name in ("recalcUnicodeRanges", "recalcCodePageRanges", "recalcAvgCharWidth"):
        if hasattr(os2, method_name):
            try:
                getattr(os2, method_name)(fb.font)
            except Exception:
                pass
    if getattr(os2, "ulCodePageRange1", 0) == 0:
        os2.ulCodePageRange1 = 1
    if getattr(os2, "ulUnicodeRange1", 0) == 0:
        os2.ulUnicodeRange1 = 1

    # Гарантируем валидный Windows BMP name-блок (platformID=3, platEncID=1, langID=0x409)
    name_tbl = fb.font["name"]
    for nid, nval in [
        (1, clean_family),
        (2, "Regular"),
        (3, f"1.000;DVF2;{ps_name}"),
        (4, f"{clean_family} Regular"),
        (5, "Version 1.000"),
        (6, ps_name),
    ]:
        name_tbl.setName(nval, nid, 3, 1, 0x409)

    fb.save(output_path)

    # Самопроверка записанного файла шрифта (ловит повреждённые таблицы сразу, до открытия в Windows)
    check_tt = TTFont(output_path)
    required = ("head", "hhea", "maxp", "hmtx", "cmap", "OS/2", "name", "post") + (("CFF ",) if is_otf else ("glyf", "loca"))
    missing_tbls = [t for t in required if t not in check_tt]
    magic = check_tt["head"].magicNumber
    has_win_cmap = any(st.platformID == 3 and st.platEncID in (1, 10) for st in check_tt["cmap"].tables)
    chk_ps = check_tt["name"].getName(6, 3, 1, 0x409)
    check_tt.close()
    if missing_tbls or magic != 0x5F0F3CF5 or not has_win_cmap or chk_ps is None:
        raise RuntimeError(
            f"Ошибка валидации сохранённого шрифта {output_path}: "
            f"missing={missing_tbls}, magic={hex(magic)}, win_cmap={has_win_cmap}, psName={chk_ps}"
        )

    return preserved_latin, generated_latin, preserved_other


# ---------------------------------------------------------------------------
# Интерактивный режим перегенерации и замены отдельных букв (в т.ч. оригинальных)
# ---------------------------------------------------------------------------

def _quad_cache_key(refs: Sequence[str]) -> str:
    """Формирует устойчивый ключ папки для четвёрки эталонов (безопасен на Windows и для кириллицы)."""
    ids = sorted(CHAR_TO_ID[c] for c in refs if c in CHAR_TO_ID)
    return "ids_" + "_".join(f"{i:02d}" for i in ids)


def _unicode_file_tag(ch_or_cp: object) -> str:
    """Универсальный тег имени файла по коду Unicode: 'A' -> 'U+0041', 'А' -> 'U+0410'."""
    cp = ord(ch_or_cp) if isinstance(ch_or_cp, str) else int(ch_or_cp)
    return f"U+{cp:04X}"


def _safe_char_file_tag(ch: str) -> str:
    """Безопасный тег имени файла для любой буквы в формате Unicode (U+XXXX)."""
    return _unicode_file_tag(ch)


def parse_custom_refs_arg(raw: str, n_shot: int, valid_chars: Sequence[str]) -> List[List[str]]:
    """Разбирает строку вида 'O,C,R,D;b,o,d,c' в список валидных четвёрок эталонов."""
    avail = {c for c in valid_chars if c in CHAR_TO_ID}
    quads: List[List[str]] = []
    for block in (raw or "").split(";"):
        block = block.strip()
        if not block:
            continue
        toks = [t.strip() for t in re.split(r"[\s,]+", block) if t.strip()]
        if len(toks) == 1 and len(toks[0]) == n_shot:
            toks = list(toks[0])
        uniq = sorted({t for t in toks if len(t) == 1 and t in avail}, key=lambda c: CHAR_TO_ID[c])
        if len(uniq) == n_shot:
            quads.append(uniq)
    return quads


def parse_refine_choice(raw: str, target_ch: str, valid_ids: set) -> Tuple[str, object]:
    """
    Разбирает ввод пользователя в интерактивном режиме:
      • 'a10', 'a:7', 'a 7', '7', 'а10', 'а:7' -> ('pick', 10)
      • '0' -> ('keep_zero', 0)  (оставить текущий / сбросить замену)
      • 's', 'skip', '' -> ('skip', None)
      • '+', 'more' -> ('more', None)
      • 'refs=O,C,R,D' или 'O,C,R,D' -> ('refs', ['O', 'C', 'R', 'D'])
      • 'q', 'quit', 'exit' -> ('quit', None)
    """
    s = (raw or "").strip()
    if not s:
        return ("skip", None)
    sl = s.lower()
    if sl in ("s", "skip", "п", "пропустить"):
        return ("skip", None)
    if sl in ("q", "quit", "exit", "в", "выход"):
        return ("quit", None)
    if sl in ("+", "more", "ещё", "еще"):
        return ("more", None)
    if sl.startswith("refs=") or ("," in s and len(s.split(",")) >= 2):
        body = s.split("=", 1)[1].strip() if "=" in s else s
        toks = [t.strip() for t in re.split(r"[\s,]+", body) if t.strip()]
        if len(toks) == 1 and len(toks[0]) > 1:
            toks = list(toks[0])
        return ("refs", toks)
    if sl in ("0", "keep", "reset", "orig", "оставить"):
        return ("keep_zero", 0)

    # Форматы вида: a10 | a:10 | a 10 | а10 | а:7 | 10
    m = re.match(r"^(?:(.)\s*[:\- ]?\s*)?(\d+)$", s)
    if m:
        prefix_ch, num_str = m.group(1), m.group(2)
        num = int(num_str)
        if num == 0:
            return ("keep_zero", 0)
        if prefix_ch is not None and prefix_ch != target_ch and prefix_ch.lower() != target_ch.lower():
            return ("invalid", f"Буква '{prefix_ch}' не совпадает с активной '{target_ch}'.")
        if num in valid_ids:
            return ("pick", num)
        return ("invalid", f"Номер {num} отсутствует на листе (доступно: 1..{max(valid_ids) if valid_ids else 0}).")

    return ("invalid", f"Не понял команду '{s}'. Примеры: {target_ch}10, {target_ch}:7, 7, 0, +, refs=O,C,R,D, s")


def render_current_glyph_gray(
    ch: str,
    font_path: Optional[str],
    real_letters_png: Dict[str, str],
    selected_svg: str = "",
    fill_rule: str = "nonzero",
    size: int = 96,
) -> Optional[np.ndarray]:
    """Рендерит текущий вариант буквы [ch0] для сравнения сверху на листе выбора."""
    if selected_svg and os.path.isfile(selected_svg):
        return render_svg_to_gray(selected_svg, size=size, fill_rule=fill_rule, auto_fit=True)
    png_p = real_letters_png.get(ch)
    if png_p and os.path.isfile(png_p):
        try:
            im = Image.open(png_p).convert("L").resize((size, size), Image.Resampling.LANCZOS)
            return np.array(im, dtype=np.uint8)
        except Exception:
            pass
    if font_path and os.path.isfile(font_path):
        try:
            from fontTools.ttLib import TTFont

            tt = TTFont(font_path)
            has_cp = ord(ch) in (tt.getBestCmap() or {})
            tt.close()
            if has_cp:
                pil_f = ImageFont.truetype(font_path, int(size * 0.78))
                canvas = Image.new("L", (size, size), 255)
                draw = ImageDraw.Draw(canvas)
                bb = pil_f.getbbox(ch)
                if bb is not None:
                    w, h = bb[2] - bb[0], bb[3] - bb[1]
                    draw.text(((size - w) // 2 - bb[0], (size - h) // 2 - bb[1]), ch, fill=0, font=pil_f)
                    return np.array(canvas, dtype=np.uint8)
        except Exception:
            pass
    return None


def save_refine_sheet(
    ch: str,
    current_gray: Optional[np.ndarray],
    quad_blocks: Sequence[Dict[str, object]],
    out_png_path: str,
    fill_rule: str = "nonzero",
    selected_svg: str = "",
    is_original: bool = False,
) -> Dict[int, str]:
    """
    Формирует наглядное изображение выбора вариантов по группам четвёрок эталонов:
      a (O, C, R, D)
      a1  a2  a3  a4  a5  a6

      a (b, o, d, c)
      a7  a8  a9  a10
    Возвращает отображение {уникальный_номер: путь_к_svg}.
    """
    cols = 6
    cell = 96
    cap_h = 24
    pad = 16
    gap = 10
    block_title_h = 28
    top_h = 56
    current_block_h = (block_title_h + cell + cap_h + 18) if current_gray is not None else 0

    id_to_svg: Dict[int, str] = {}
    blocks_layout = []
    cur_num = 1
    total_h = top_h + current_block_h + pad

    for blk in quad_blocks:
        items = list(blk["items"])  # List[Tuple[int, str]]
        refs = list(blk["refs"])    # List[str]
        assigned = []
        for s_idx, svg_p in items:
            id_to_svg[cur_num] = svg_p
            assigned.append((cur_num, s_idx, svg_p))
            cur_num += 1
        n_rows = max(1, (len(assigned) + cols - 1) // cols)
        blk_h = block_title_h + n_rows * (cell + cap_h + gap) + 14
        blocks_layout.append((refs, assigned, blk_h))
        total_h += blk_h

    img_w = pad * 2 + cols * cell + (cols - 1) * gap
    img_w = max(img_w, 720)
    sheet = Image.new("RGB", (img_w, max(total_h, 240)), (247, 244, 238))
    draw = ImageDraw.Draw(sheet)

    f_title = _load_ui_font(18)
    f_sec = _load_ui_font(16)
    f_lbl = _load_ui_font(14)
    f_hint = _load_ui_font(12)

    status_txt = "оригинальная буква" if is_original else "генерируемая буква"
    draw.text((pad, 12), f"Перерисовка символа «{ch}» ({status_txt})", fill=(28, 25, 23), font=f_title)
    refs_example = ",".join(CYRILLIC_BASE_REFS_8) if ACTIVE_SCRIPT == "cyrillic" else "O,C,R,D"
    draw.text(
        (pad, 36),
        f"Введите в консоли: {ch}10 или {ch}:7 (0 = оставить текущий, + = ещё наборы, refs={refs_example}, s = пропустить)",
        fill=(87, 83, 78),
        font=f_hint,
    )
    draw.line([(pad, top_h - 4), (img_w - pad, top_h - 4)], fill=(216, 208, 195), width=1)

    y = top_h + 8
    if current_gray is not None:
        cur_tag = "оригинал шрифта" if (is_original and not selected_svg) else "текущий выбранный вариант"
        draw.text((pad, y), f"{ch} ({cur_tag})", fill=(28, 25, 23), font=f_sec)
        y += block_title_h
        thumb0 = Image.fromarray(current_gray, mode="L").resize((cell - 8, cell - 8), Image.Resampling.LANCZOS).convert("RGB")
        draw.rectangle([pad, y, pad + cell, y + cell], fill=(255, 255, 255), outline=(120, 113, 108), width=2)
        sheet.paste(thumb0, (pad + 4, y + 4))
        draw.text((pad + 4, y + cell + 4), f"{ch}0 (текущий)", fill=(87, 83, 78), font=f_lbl)
        y += cell + cap_h + 18

    all_sheet_paths = [svg_p for _, assigned, _ in blocks_layout for _, _, svg_p in assigned]
    has_wo = any(p.lower().endswith("_wo_refine.svg") for p in all_sheet_paths)
    has_ref = any(p.lower().endswith("_refined.svg") for p in all_sheet_paths)
    show_var_tag = has_wo and has_ref

    for refs, assigned, _blk_h in blocks_layout:
        refs_str = ", ".join(refs)
        draw.text((pad, y), f"{ch} ({refs_str})", fill=(28, 25, 23), font=f_sec)
        y += block_title_h
        for idx_i, (uid, _s_idx, svg_p) in enumerate(assigned):
            row = idx_i // cols
            col = idx_i % cols
            x = pad + col * (cell + gap)
            cy = y + row * (cell + cap_h + gap)
            gray = render_svg_to_gray(svg_p, size=96, fill_rule=fill_rule, auto_fit=True)
            thumb = Image.fromarray(gray, mode="L").resize((cell - 8, cell - 8), Image.Resampling.LANCZOS).convert("RGB")
            is_sel = bool(selected_svg) and os.path.abspath(svg_p) == os.path.abspath(selected_svg)
            q_info = _analyze_svg_quality(svg_p)
            is_bad = bool(q_info.get("is_broken"))
            bg = (255, 255, 255)
            if is_sel:
                border_c = (22, 163, 74)
                border_w = 3
            elif is_bad:
                border_c = (220, 38, 38)
                border_w = 2
            else:
                border_c = (216, 208, 195)
                border_w = 1
            draw.rectangle([x, cy, x + cell, cy + cell], fill=bg, outline=border_c, width=border_w)
            sheet.paste(thumb, (x + 4, cy + 4))
            var_tag = ""
            if show_var_tag:
                lp = svg_p.lower()
                if lp.endswith("_wo_refine.svg"):
                    var_tag = " (w)"
                elif lp.endswith("_refined.svg"):
                    var_tag = " (r)"
            bad_tag = " (!)" if is_bad else ""
            label = f"{ch}{uid}{var_tag}{bad_tag}" + (" *" if is_sel else "")
            lbl_color = (22, 101, 52) if is_sel else ((185, 28, 28) if is_bad else (28, 25, 23))
            draw.text((x + 4, cy + cell + 4), label, fill=lbl_color, font=f_lbl)
        n_rows = max(1, (len(assigned) + cols - 1) // cols)
        y += n_rows * (cell + cap_h + gap) + 14

    os.makedirs(os.path.dirname(os.path.abspath(out_png_path)) or ".", exist_ok=True)
    sheet.save(out_png_path)
    return id_to_svg


def _copy_targeted_svgs_to_cache(src_svgs_dir: str, cache_svgs_dir: str, target_chars: Sequence[str]) -> None:
    """Копирует сгенерированные SVG только для запрошенных букв в кэш конкретной четвёрки."""
    os.makedirs(cache_svgs_dir, exist_ok=True)
    target_ids = {CHAR_TO_ID[c] for c in target_chars if c in CHAR_TO_ID}
    for p in glob.glob(os.path.join(src_svgs_dir, "*.svg")):
        stem = Path(p).stem
        m = re.match(r"^(?:syn|char|out)[_\-](\d{1,3})[_\-]", stem, re.IGNORECASE)
        if not m:
            continue
        if int(m.group(1)) in target_ids:
            shutil.copy2(p, os.path.join(cache_svgs_dir, os.path.basename(p)))


def run_interactive_refinement(
    *,
    repo_dir: str,
    ckpt_path: str,
    temp_ttf_path: str,
    found_letters: Dict[str, str],
    out_path: str,
    family_name: str,
    src_type: str,
    src_path: str,
    grouped_svgs: Dict[str, List[Tuple[int, str]]],
    selected_samples: Dict[str, int],
    svg_overrides: Dict[str, str],
    overrides_path: str,
    specimen_path: str,
    work_dir: str,
    potrace_bin: str,
    blur_radius: float,
    fill_rule: str,
    max_seq_len: int,
    ref_nshot_limit: int,
    use_cpu: bool,
    initial_letters_raw: str = "",
    num_quads: int = 4,
    quad_samples: int = 4,
    custom_refs_raw: str = "",
    svg_variant: str = "refined",
    homoglyphs_mode: str = "none",
    homoglyphs_overwrite: bool = False,
) -> Dict[str, str]:
    """
    Интерактивный диалог перегенерации и замены отдельных букв (в том числе оригинальных!).
    Для каждой выбранной буквы:
      1. Запускает test_few_shot.py ТОЛЬКО для недостающих в кэше целевых букв (DVF2_TARGET_CHAR_IDS).
      2. Формирует единое изображение refine_<id>.png с заголовками по четвёркам эталонов:
         a (O, C, R, D) -> a1 a2 ... a6
         a (b, o, d, c) -> a7 a8 ... a10
      3. Принимает выбор вида a10 / a:7 / 7 / 0 / + / refs=O,C,R,D / s.
      4. Мгновенно сохраняет selection_overrides.json и пересобирает выходной шрифт + font_specimen.png.
    """
    ckpt_nshot = detect_ckpt_nshot(ckpt_path, default=4)
    if ref_nshot_limit and ref_nshot_limit > 0 and ref_nshot_limit != ckpt_nshot:
        n_shot = ckpt_nshot
    else:
        n_shot = ckpt_nshot

    valid_chars = list(found_letters.keys())
    if len([c for c in valid_chars if c in CHAR_TO_ID]) < n_shot:
        log(f"[интерактив] Недостаточно эталонных букв ({len(valid_chars)} < {n_shot}) для перегенерации.")
        return svg_overrides

    cache_root = os.path.join(work_dir, "refine_cache")
    os.makedirs(cache_root, exist_ok=True)

    # Измеряем сложность контуров, чтобы отдавать приоритет простым/чистым эталонам
    complexity_map = _measure_ttf_glyph_complexity(temp_ttf_path)

    # Формируем базовый список четвёрок: сначала --custom-refs, затем автоподбор разнообразных четвёрок
    quads: List[List[str]] = []
    seen_qkeys = set()
    for q in parse_custom_refs_arg(custom_refs_raw, n_shot, valid_chars):
        qk = _quad_cache_key(q)
        if qk not in seen_qkeys:
            seen_qkeys.add(qk)
            quads.append(q)
    if len(quads) < max(1, num_quads):
        extra = generate_diverse_ref_quads(
            valid_chars,
            n_shot=n_shot,
            count=max(1, num_quads) - len(quads),
            exclude_keys={"".join(q) for q in quads},
            complexity_map=complexity_map,
        )
        for q in extra:
            qk = _quad_cache_key(q)
            if qk not in seen_qkeys:
                seen_qkeys.add(qk)
                quads.append(q)
    if not quads:
        log(f"[интерактив] Не удалось подобрать ни одного набора по {n_shot} эталонов.")
        return svg_overrides

    def _parse_letter_queue(raw_txt: str) -> List[str]:
        out: List[str] = []
        cleaned = raw_txt.replace(",", " ").replace(";", " ")
        tokens = cleaned.split()
        for tok in tokens:
            if len(tok) == 1 and tok in CHAR_TO_ID and tok not in out:
                out.append(tok)
            else:
                for ch_t in tok:
                    if ch_t in CHAR_TO_ID and ch_t not in out:
                        out.append(ch_t)
        return out

    def _ensure_quad_generated(quad: Sequence[str], chars_needed: Sequence[str]) -> str:
        qk = _quad_cache_key(quad)
        q_svgs_dir = os.path.join(cache_root, qk, "svgs_single")
        os.makedirs(q_svgs_dir, exist_ok=True)
        existing_map = discover_candidate_svgs(q_svgs_dir, variant=svg_variant)
        missing_in_cache = [c for c in chars_needed if c in CHAR_TO_ID and len(existing_map.get(c, [])) < 1]
        if missing_in_cache:
            log(f"      [кэш {''.join(quad)}] Генерация ТОЛЬКО {len(missing_in_cache)} букв: {''.join(missing_in_cache)} (сэмплов={quad_samples}) ...")
            gen_dir = run_dvf2_pipeline(
                repo_dir=repo_dir,
                ckpt_path=ckpt_path,
                temp_ttf_path=temp_ttf_path,
                valid_chars=valid_chars,
                real_letters_png=found_letters,
                n_samples=quad_samples,
                max_seq_len=max_seq_len,
                ref_nshot_limit=n_shot,
                explicit_refs=quad,
                use_cpu=use_cpu,
                target_chars=missing_in_cache,
            )
            _copy_targeted_svgs_to_cache(gen_dir, q_svgs_dir, missing_in_cache)
        return q_svgs_dir

    def _repack_now() -> None:
        with open(overrides_path, "w", encoding="utf-8") as f:
            json.dump(svg_overrides, f, ensure_ascii=False, indent=2)
        kept_a, gen_a, kept_o = assemble_final_font(
            output_path=out_path,
            family_name=family_name,
            source_type=src_type,
            source_font_path=src_path if src_type == "font" else None,
            real_letters_png=found_letters,
            grouped_svgs=grouped_svgs,
            selected_samples=selected_samples,
            potrace_bin=potrace_bin,
            blur_radius=blur_radius,
            svg_overrides=svg_overrides,
            homoglyphs_mode=homoglyphs_mode,
            homoglyphs_overwrite=homoglyphs_overwrite,
        )
        script_lbl = "кириллица" if ACTIVE_SCRIPT == "cyrillic" else "латиница"
        save_specimen_preview(out_path, specimen_path, title=f"{family_name} | {script_lbl}: {kept_a} исх. + {gen_a} DVF2 | прочих: {kept_o}")
        log(f"      [обновлено] {out_path} ({kept_a} исх. + {gen_a} DVF2) | образец: {specimen_path}")

    log("\n=== Интерактивный режим перерисовки отдельных букв ===")
    log("Можно выбирать как сгенерированные, так и уже существующие ОРИГИНАЛЬНЫЕ буквы шрифта.")
    log(f"Активный алфавит: {ACTIVE_SCRIPT} ({len(ALL_LATIN)} букв) | Наборов по {n_shot} эталонов: {len(quads)} | Сэмплов на набор: {quad_samples}")

    pending_queue = _parse_letter_queue(initial_letters_raw)
    first_round = True

    while True:
        if not pending_queue:
            if not first_round:
                pass
            try:
                raw_letters = input("\nКакие буквы перерисовать (через запятую/пробел, например a,g,B; Enter = завершить): ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not raw_letters or raw_letters.lower() in ("q", "quit", "exit"):
                break
            pending_queue = _parse_letter_queue(raw_letters)
            if not pending_queue:
                log(f"  [!] Не найдено допустимых букв активного алфавита ({ACTIVE_SCRIPT}).")
                continue

        first_round = False
        batch_chars = list(pending_queue)
        pending_queue = []

        # Ускорение: генерируем все запрошенные буквы для каждой четвёрки ОДНИМ прогоном!
        for q in quads:
            _ensure_quad_generated(q, batch_chars)

        for ch in batch_chars:
            active_quads = list(quads)
            is_orig = ch in found_letters
            while True:
                quad_blocks = []
                for q in active_quads:
                    q_dir = _ensure_quad_generated(q, [ch])
                    q_grouped = discover_candidate_svgs(q_dir, variant=svg_variant)
                    items = q_grouped.get(ch, [])
                    if items:
                        quad_blocks.append({"refs": q, "items": items})

                cur_svg = svg_overrides.get(ch, "")
                cur_gray = render_current_glyph_gray(
                    ch,
                    font_path=src_path if src_type == "font" else None,
                    real_letters_png=found_letters,
                    selected_svg=cur_svg,
                    fill_rule=fill_rule,
                )
                sheet_path = os.path.join(work_dir, f"refine_{_safe_char_file_tag(ch)}.png")
                id_to_svg = save_refine_sheet(
                    ch=ch,
                    current_gray=cur_gray,
                    quad_blocks=quad_blocks,
                    out_png_path=sheet_path,
                    fill_rule=fill_rule,
                    selected_svg=cur_svg,
                    is_original=is_orig,
                )
                q_stats = [_analyze_svg_quality(p) for p in id_to_svg.values()]
                avg_cmds = (sum(int(q["cmd_count"]) for q in q_stats) / float(len(q_stats))) if q_stats else 0.0
                avg_tail = (sum(int(q["tail_repeat"]) for q in q_stats) / float(len(q_stats))) if q_stats else 0.0
                n_total = len(q_stats)
                n_bad = sum(1 for q in q_stats if q["is_broken"])
                n_clean = n_total - n_bad
                log(f"\n  -> Откройте изображение для «{ch}»: {sheet_path} (вариантов: {n_total}, чистых: {n_clean}, брак/обрубки (!): {n_bad})")
                log(f"     [диагностика] fill_rule={fill_rule}, variant={svg_variant}, ср. команд={avg_cmds:.1f}, ср. повтор конца={avg_tail:.1f}")
                if n_bad > 0 and avg_tail >= 10.0:
                    log(
                        f"     [причина] Модель DeepVecFont-v2 застревает на одной точке до лимита шагов (без EOS), "
                        f"поэтому линия замыкания режет контур по диагонали. Красная рамка и (!) отмечают такие варианты."
                    )
                    if n_clean <= max(1, n_total // 6):
                        _tip_refs = ",".join(CYRILLIC_BASE_REFS_8) if ACTIVE_SCRIPT == "cyrillic" else "l,o,p,v"
                        log(f"     [совет] Нажмите «+» для новых наборов эталонов, или введите свои: refs={_tip_refs} (либо перезапустите с --quad-samples 8)")
                if avg_cmds < 8.0 and svg_variant == "refined" and id_to_svg:
                    log(f"     [совет] Пути очень короткие — попробуйте без перегенерации: --repack-only --refine {ch} --svg-variant both")
                for b_i, blk in enumerate(quad_blocks):
                    _cnt = len(blk["items"])
                    start_id = sum(len(x["items"]) for x in quad_blocks[:b_i]) + 1
                    end_id = start_id + _cnt - 1
                    log(f"     {ch} ({', '.join(blk['refs'])}) -> {ch}{start_id}..{ch}{end_id}")

                _refs_hint = ",".join(CYRILLIC_BASE_REFS_8) if ACTIVE_SCRIPT == "cyrillic" else "O,C,R,D"
                try:
                    ans = input(f"  Выбор для «{ch}» ({ch}10 / {ch}:7 / 0 = оставить / + = ещё наборы / refs={_refs_hint} / s = пропустить): ")
                except (EOFError, KeyboardInterrupt):
                    print()
                    return svg_overrides

                action, payload = parse_refine_choice(ans, ch, set(id_to_svg.keys()))
                if action == "quit":
                    return svg_overrides
                if action == "skip":
                    log(f"     [пропущено] «{ch}» остаётся без изменений.")
                    break
                if action == "keep_zero":
                    if ch in svg_overrides:
                        del svg_overrides[ch]
                        _repack_now()
                        log(f"     [сброс] Для «{ch}» возвращён исходный вариант.")
                    else:
                        log(f"     [оставлено] Для «{ch}» сохранён текущий вариант.")
                    break
                if action == "more":
                    excl = {"".join(q) for q in active_quads}
                    more_qs = generate_diverse_ref_quads(valid_chars, n_shot=n_shot, count=2, exclude_keys=excl, complexity_map=complexity_map)
                    if not more_qs:
                        log(f"     [!] Других уникальных наборов по {n_shot} эталонов больше нет.")
                    else:
                        active_quads.extend(more_qs)
                        for mq in more_qs:
                            if _quad_cache_key(mq) not in {_quad_cache_key(x) for x in quads}:
                                quads.append(mq)
                        log(f"     [+] Добавлено наборов эталонов: {'; '.join(', '.join(q) for q in more_qs)}")
                    continue
                if action == "refs":
                    cand_toks = list(payload)  # type: ignore[arg-type]
                    try:
                        custom_q = select_diverse_refs(valid_chars, n_shot=n_shot, explicit_refs=cand_toks)
                    except ValueError as e:
                        log(f"     [!] {e}")
                        continue
                    if _quad_cache_key(custom_q) not in {_quad_cache_key(x) for x in active_quads}:
                        active_quads.append(custom_q)
                        if _quad_cache_key(custom_q) not in {_quad_cache_key(x) for x in quads}:
                            quads.append(custom_q)
                        log(f"     [+] Добавлен пользовательский набор эталонов: ({', '.join(custom_q)})")
                    else:
                        log(f"     [i] Набор ({', '.join(custom_q)}) уже показан выше.")
                    continue
                if action == "pick":
                    chosen_num = int(payload)  # type: ignore[arg-type]
                    svg_overrides[ch] = os.path.abspath(id_to_svg[chosen_num])
                    log(f"     [выбрано] {ch}{chosen_num} -> {svg_overrides[ch]}")
                    _repack_now()
                    break
                log(f"     [!] {payload}")

    return svg_overrides


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_pick_arg(raw: str) -> Dict[str, int]:
    """Разбирает строку вида 'B=3,g=5,Q=1' в {'B': 3, 'g': 5, 'Q': 1}."""
    out: Dict[str, int] = {}
    if not raw.strip():
        return out
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"Некорректный формат --pick '{part}'. Ожидается вид 'B=3,g=5'.")
        k, v = part.split("=", 1)
        ch = k.strip()
        if ch not in CHAR_TO_ID:
            raise ValueError(f"Неизвестный символ '{ch}' в --pick (активный алфавит: {ACTIVE_SCRIPT}, {len(ALL_LATIN)} букв).")
        out[ch] = int(v.strip())
    return out


# ---------------------------------------------------------------------------
# Умный флаг -o (шрифт / превью .png / папка проекта svg+png+base_font.ttf)
# ---------------------------------------------------------------------------

def _sha256_file(path: str) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_output_mode(raw_output: str) -> Tuple[str, str]:
    """
    Определяет режим вывода по значению -o/--output:
      • .ttf / .otf -> ('font', abs_path)
      • .png        -> ('preview', abs_path)  — сохраняет font_specimen.png без сборки постоянного шрифта
      • папка (существующая, со слэшем на конце или без расширения) -> ('folder', abs_path)
      • прочие расширения -> SystemExit с понятной ошибкой
    """
    raw = (raw_output or "").strip()
    if not raw:
        raise SystemExit("[ошибка] Не указан путь в -o / --output.")
    has_trailing_sep = raw.endswith(("/", "\\"))
    abs_p = os.path.abspath(raw)
    if has_trailing_sep or os.path.isdir(abs_p):
        return ("folder", abs_p)
    ext = os.path.splitext(abs_p)[1].lower()
    if ext in {".ttf", ".otf"}:
        return ("font", abs_p)
    if ext == ".png":
        return ("preview", abs_p)
    if ext == "":
        return ("folder", abs_p)
    raise SystemExit(
        f"[ошибка] Неподдерживаемый формат в --output: '{ext}' ({raw}). "
        "Используйте .ttf, .otf, .png (для font_specimen.png) или путь к папке (без расширения)."
    )


def is_project_folder(path: str) -> bool:
    """Возвращает True, если папка является проектом глифов (содержит manifest.json или подпапки svg/ / png/)."""
    if not os.path.isdir(path):
        return False
    if os.path.isfile(os.path.join(path, "manifest.json")):
        return True
    for sub, exts in (("svg", {".svg"}), ("png", IMAGE_EXTS)):
        sub_dir = os.path.join(path, sub)
        if os.path.isdir(sub_dir):
            try:
                if any(os.path.splitext(fn)[1].lower() in exts for fn in os.listdir(sub_dir)):
                    return True
            except OSError:
                pass
    return False


def _find_base_font_in_project(project_dir: str, manifest: Optional[Dict[str, object]] = None) -> Optional[str]:
    """Ищет base_font.ttf / base_font.otf внутри папки проекта."""
    if manifest:
        bf_name = str(manifest.get("base_font") or "").strip()
        if bf_name:
            cand = os.path.join(project_dir, bf_name)
            if os.path.isfile(cand):
                return cand
    for fn in ("base_font.ttf", "base_font.otf"):
        cand = os.path.join(project_dir, fn)
        if os.path.isfile(cand):
            return cand
    return None


def _export_font_glyph_to_svg(gset, gname: str, out_svg_path: str) -> bool:
    """Экспортирует глиф из fontTools glyphSet в чистый SVG (ось Y вниз, пригоден для Inkscape)."""
    from fontTools.pens.boundsPen import BoundsPen
    from fontTools.pens.recordingPen import DecomposingRecordingPen

    if gname not in gset:
        return False
    bp = BoundsPen(gset)
    gset[gname].draw(bp)
    if bp.bounds is None:
        return False
    x0, y0, x1, y1 = bp.bounds
    bw = max(x1 - x0, 1.0)
    bh = max(y1 - y0, 1.0)
    pad = max(bw, bh) * 0.08
    vb_w = bw + pad * 2.0
    vb_h = bh + pad * 2.0

    def _pt(p: Tuple[float, float]) -> str:
        sx = (p[0] - x0) + pad
        sy = (y1 - p[1]) + pad
        return f"{sx:.2f} {sy:.2f}"

    # Переводим квадратичные кривые TrueType в кубические C для универсальности SVG
    from fontTools.pens.qu2cuPen import Qu2CuPen

    rec = DecomposingRecordingPen(gset)
    gset[gname].draw(rec)

    class _SVGCubicPen:
        def __init__(self) -> None:
            self.cmds: List[str] = []

        def moveTo(self, p0):
            self.cmds.append(f"M {_pt(p0)}")

        def lineTo(self, p1):
            self.cmds.append(f"L {_pt(p1)}")

        def curveTo(self, *points):
            if len(points) == 3:
                self.cmds.append(f"C {_pt(points[0])} {_pt(points[1])} {_pt(points[2])}")
            elif len(points) > 3:
                # На случай цепочки точек (если вызовет pen напрямую)
                prev = points[0]
                for pt in points[1:]:
                    self.cmds.append(f"L {_pt(pt)}")
                    prev = pt
                _ = prev

        def qCurveTo(self, *points):
            pass

        def closePath(self):
            self.cmds.append("Z")

        def endPath(self):
            self.cmds.append("Z")

        def addComponent(self, baseGlyphName, transformation):
            pass

    svg_pen = _SVGCubicPen()
    qu2cu = Qu2CuPen(svg_pen, max_err=1.0, all_cubic=True)
    rec.replay(qu2cu)
    if not svg_pen.cmds:
        return False

    d_str = " ".join(svg_pen.cmds)
    svg_txt = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {vb_w:.2f} {vb_h:.2f}" '
        f'width="{vb_w:.2f}" height="{vb_h:.2f}">\n'
        f'  <path d="{d_str}" fill="black" />\n'
        f'</svg>\n'
    )
    os.makedirs(os.path.dirname(out_svg_path) or ".", exist_ok=True)
    with open(out_svg_path, "w", encoding="utf-8") as f:
        f.write(svg_txt)
    return True


def _render_char_png_from_svg(svg_path: str, out_png_path: str, fill_rule: str = "nonzero", size: int = CANVAS_SIZE) -> bool:
    """Рендерит SVG-глиф в чистый квадратный grayscale PNG (255=фон, 0=штрих)."""
    gray = render_svg_to_gray(svg_path, size=size, fill_rule=fill_rule, auto_fit=True)
    if gray is None:
        return False
    os.makedirs(os.path.dirname(out_png_path) or ".", exist_ok=True)
    Image.fromarray(gray, mode="L").save(out_png_path)
    return True


def _match_codepoint_from_stem(stem: str) -> Optional[int]:
    """Восстанавливает любой Unicode codepoint по имени файла (U+0041, uni0410, а также legacy id00_U, U_A, L_a, A)."""
    s = stem.strip()
    if not s:
        return None
    m_uni = re.match(r"^(?:uni|u\+)([0-9A-Fa-f]{4,6})$", s, re.IGNORECASE)
    if m_uni:
        cp = int(m_uni.group(1), 16)
        return cp if 0 <= cp <= 0x10FFFF else None
    m = re.match(r"^id(\d+)_[UL]$", s, re.IGNORECASE)
    if m:
        cid = int(m.group(1))
        ch = ID_TO_CHAR.get(cid)
        return ord(ch) if ch else None
    if len(s) == 3 and s[:2] in ("U_", "L_"):
        return ord(s[2])
    if len(s) == 1 and s in CHAR_TO_ID:
        return ord(s)
    return None


def _match_char_from_stem(stem: str) -> Optional[str]:
    """Восстанавливает символ активного алфавита по имени файла (U+0041, uni0410, id00_U, U_A, L_a, A)."""
    cp = _match_codepoint_from_stem(stem)
    if cp is None:
        return None
    ch = chr(cp)
    return ch if ch in CHAR_TO_ID else None


def load_project_folder(project_dir: str) -> Dict[str, object]:
    """
    Читает папку проекта глифов (manifest.json + svg/ + png/ + опционально base_font.ttf/.otf).
    Приоритет источников: svg/ -> png/ (fallback).
    """
    manifest_path = os.path.join(project_dir, "manifest.json")
    manifest: Dict[str, object] = {}
    if os.path.isfile(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
        except Exception as e:
            log(f"[предупреждение] Не удалось прочитать {manifest_path}: {e}")
            manifest = {}

    base_font_path = _find_base_font_in_project(project_dir, manifest)

    return {
        "project_dir": project_dir,
        "manifest": manifest,
        "base_font_path": base_font_path,
        "script_mode": str(manifest.get("script_mode") or "").strip().lower(),
        "char_num": manifest.get("char_num"),
        "charset": str(manifest.get("charset") or ""),
        "fill_rule": str(manifest.get("fill_rule") or "nonzero"),
    }


def resolve_project_glyphs(project_info: Dict[str, object]) -> Dict[str, object]:
    """
    Сканирует svg/ и png/ проекта по Unicode-именам (U+XXXX, uniXXXX) и legacy-именам (idXX_U/L, U_A, L_a),
    связывая файлы с любыми Unicode codepoint и проверяя sha256 нетронутых оригиналов.
    """
    project_dir = str(project_info["project_dir"])
    manifest = project_info.get("manifest") or {}
    m_glyphs = manifest.get("glyphs", {}) if isinstance(manifest, dict) else {}
    if not isinstance(m_glyphs, dict):
        m_glyphs = {}
    base_font_path = project_info.get("base_font_path")

    glyph_svgs_cp: Dict[int, str] = {}
    glyph_pngs_cp: Dict[int, str] = {}
    untouched_orig_cp = set()

    # 1) Сначала читаем записи из manifest.json (точный маппинг для любых Unicode-кодов)
    for key, meta in m_glyphs.items():
        if not isinstance(meta, dict):
            continue
        cp_val = meta.get("unicode")
        if isinstance(cp_val, int):
            cp = cp_val
        elif isinstance(key, str) and len(key) == 1:
            cp = ord(key)
        else:
            cp = _match_codepoint_from_stem(str(key))
        if cp is None or not (0 <= cp <= 0x10FFFF):
            continue
        svg_rel = str(meta.get("svg") or "").strip()
        png_rel = str(meta.get("png") or "").strip()
        svg_p = os.path.join(project_dir, svg_rel) if svg_rel else ""
        png_p = os.path.join(project_dir, png_rel) if png_rel else ""
        if svg_p and os.path.isfile(svg_p):
            glyph_svgs_cp[cp] = svg_p
            if (
                base_font_path
                and str(meta.get("source") or "") == "original"
                and meta.get("svg_sha256")
            ):
                try:
                    if _sha256_file(svg_p) == str(meta["svg_sha256"]):
                        untouched_orig_cp.add(cp)
                except OSError:
                    pass
        if png_p and os.path.isfile(png_p):
            glyph_pngs_cp[cp] = png_p

    # 2) Дополняем любыми файлами из подпапок svg/ и png/ (U+XXXX.svg, uniXXXX.svg, idXX_U.svg и т. д.)
    svg_dir = os.path.join(project_dir, "svg")
    if os.path.isdir(svg_dir):
        for fn in sorted(os.listdir(svg_dir)):
            if os.path.splitext(fn)[1].lower() != ".svg":
                continue
            cp = _match_codepoint_from_stem(os.path.splitext(fn)[0])
            if cp is not None and cp not in glyph_svgs_cp:
                glyph_svgs_cp[cp] = os.path.join(svg_dir, fn)

    png_dir = os.path.join(project_dir, "png")
    if os.path.isdir(png_dir):
        for fn in sorted(os.listdir(png_dir)):
            if os.path.splitext(fn)[1].lower() not in IMAGE_EXTS:
                continue
            cp = _match_codepoint_from_stem(os.path.splitext(fn)[0])
            if cp is not None and cp not in glyph_pngs_cp:
                glyph_pngs_cp[cp] = os.path.join(png_dir, fn)

    png_only_cp = {cp: p for cp, p in glyph_pngs_cp.items() if cp not in glyph_svgs_cp}

    # Символьные представления для активного алфавита (используются при запуске --ckpt)
    glyph_svgs = {chr(cp): p for cp, p in glyph_svgs_cp.items() if chr(cp) in CHAR_TO_ID}
    glyph_pngs = {chr(cp): p for cp, p in glyph_pngs_cp.items() if chr(cp) in CHAR_TO_ID}
    png_only_chars = {chr(cp): p for cp, p in png_only_cp.items() if chr(cp) in CHAR_TO_ID}
    untouched_originals = {chr(cp) for cp in untouched_orig_cp if chr(cp) in CHAR_TO_ID}
    return {
        "glyph_svgs": glyph_svgs,
        "glyph_pngs": glyph_pngs,
        "png_only_chars": png_only_chars,
        "untouched_originals": untouched_originals,
        "glyph_svgs_cp": glyph_svgs_cp,
        "glyph_pngs_cp": glyph_pngs_cp,
        "png_only_cp": png_only_cp,
        "untouched_orig_cp": untouched_orig_cp,
    }


def parse_candidates_arg(raw: str) -> Tuple[str, List[str]]:
    """
    Разбирает аргумент --candidates:
      • ''      -> ('none', [])
      • 'all'   -> ('all', [])  (кандидаты только для отсутствующих символов)
      • 'Aaf'   -> ('chars', ['A', 'a', 'f'])  (явный список любых символов активного алфавита)
    """
    val = (raw or "").strip()
    if not val:
        return ("none", [])
    if val.lower() == "all":
        return ("all", [])
    chars: List[str] = []
    seen = set()
    for ch in val:
        if ch.isspace() or ch in ",;":
            continue
        if ch not in seen:
            seen.add(ch)
            chars.append(ch)
    if not chars:
        return ("none", [])
    return ("chars", chars)


def resolve_candidates_root(out_mode: str, out_path: str) -> str:
    """
    Определяет путь к папке candidates/:
      • -o ./my_font     -> ./my_font/candidates
      • -o my_font.ttf   -> ./my_font/candidates (папка создаётся принудительно рядом со шрифтом)
      • -o preview.png   -> ./preview/candidates
    """
    if out_mode == "folder":
        return os.path.join(out_path, "candidates")
    parent = os.path.dirname(os.path.abspath(out_path)) or "."
    stem = Path(out_path).stem or "output"
    return os.path.join(parent, stem, "candidates")


def export_candidates_folder(
    candidates_root: str,
    grouped_svgs: Dict[str, List[Tuple[int, str]]],
    target_chars: Sequence[str],
    fill_rule: str = "nonzero",
    svg_variant: str = "refined",
) -> Dict[str, int]:
    """
    Экспортирует все SVG и PNG кандидаты для указанных символов:
      candidates/U+XXXX_<ch>/
        svg/01-U+XXXX.svg  (при --svg-variant both: 01-refined-U+XXXX.svg / 01-wo_refine-U+XXXX.svg)
        png/01-U+XXXX.png
    """
    os.makedirs(candidates_root, exist_ok=True)
    exported_chars = 0
    exported_svgs = 0
    exported_pngs = 0

    for ch in target_chars:
        items = grouped_svgs.get(ch) or []
        if not items:
            log(f"      [candidates] Нет сгенерированных вариантов для символа '{ch}' ({_unicode_file_tag(ch)}) — пропуск.")
            continue
        tag = _unicode_file_tag(ch)
        char_dir = os.path.join(candidates_root, f"{tag}_{ch}")
        svg_dir = os.path.join(char_dir, "svg")
        png_dir = os.path.join(char_dir, "png")
        os.makedirs(svg_dir, exist_ok=True)
        os.makedirs(png_dir, exist_ok=True)

        # Подсчёт ширины номера (минимум 2 цифры: 01..16, для >=100 -> 001..)
        if svg_variant == "both":
            per_var_items: List[Tuple[str, int, str]] = []
            var_counters: Dict[str, int] = {}
            for _, src_svg in items:
                if not src_svg or not os.path.isfile(src_svg):
                    continue
                stem_l = Path(src_svg).stem.lower()
                if stem_l.endswith("_wo_refine"):
                    v_lbl = "wo_refine"
                elif stem_l.endswith("_refined"):
                    v_lbl = "refined"
                else:
                    v_lbl = "refined"
                var_counters[v_lbl] = var_counters.get(v_lbl, 0) + 1
                per_var_items.append((v_lbl, var_counters[v_lbl], src_svg))
            max_idx = max(var_counters.values()) if var_counters else 1
            width = max(2, len(str(max_idx)))
            for v_lbl, seq_num, src_svg in per_var_items:
                f_stem = f"{seq_num:0{width}d}-{v_lbl}-{tag}"
                dst_svg = os.path.join(svg_dir, f"{f_stem}.svg")
                dst_png = os.path.join(png_dir, f"{f_stem}.png")
                clean_svg = _read_clean_svg_text(src_svg)
                with open(dst_svg, "w", encoding="utf-8") as _f_svg:
                    _f_svg.write(clean_svg)
                exported_svgs += 1
                if _render_char_png_from_svg(dst_svg, dst_png, fill_rule=fill_rule, size=CANVAS_SIZE):
                    exported_pngs += 1
        else:
            valid_items = [p for _, p in items if p and os.path.isfile(p)]
            width = max(2, len(str(len(valid_items))))
            for seq_num, src_svg in enumerate(valid_items, start=1):
                f_stem = f"{seq_num:0{width}d}-{tag}"
                dst_svg = os.path.join(svg_dir, f"{f_stem}.svg")
                dst_png = os.path.join(png_dir, f"{f_stem}.png")
                clean_svg = _read_clean_svg_text(src_svg)
                with open(dst_svg, "w", encoding="utf-8") as _f_svg:
                    _f_svg.write(clean_svg)
                exported_svgs += 1
                if _render_char_png_from_svg(dst_svg, dst_png, fill_rule=fill_rule, size=CANVAS_SIZE):
                    exported_pngs += 1
        exported_chars += 1

    return {
        "chars": exported_chars,
        "svgs": exported_svgs,
        "pngs": exported_pngs,
    }


def export_project_folder(
    out_dir: str,
    family_name: str,
    source_type: str,
    source_font_path: Optional[str],
    base_font_path: Optional[str],
    real_letters_png: Dict[str, str],
    grouped_svgs: Dict[str, List[Tuple[int, str]]],
    selected_samples: Dict[str, int],
    svg_overrides: Optional[Dict[str, str]] = None,
    existing_glyph_svgs: Optional[Dict[str, str]] = None,
    preview_path: str = "",
    specimen_path: str = "",
    fill_rule: str = "nonzero",
    potrace_bin: str = "",
    blur_radius: float = 0.0,
    assembled_font_path: str = "",
    base_font_origin: str = "",
    homoglyphs_mode: str = "none",
    homoglyphs_overwrite: bool = False,
    extra_svgs_cp: Optional[Dict[int, str]] = None,
    extra_pngs_cp: Optional[Dict[int, str]] = None,
) -> Dict[str, object]:
    """
    Экспортирует комплект глифов в папку проекта с универсальными Unicode-именами:
      <out_dir>/
        manifest.json
        base_font.ttf (или .otf — исходный шрифт либо собранный из изображений)
        svg/U+XXXX.svg
        png/U+XXXX.png
        candidates_preview.png (если есть)
        font_specimen.png      (если есть)
    """
    from fontTools.ttLib import TTFont

    svg_dir = os.path.join(out_dir, "svg")
    png_dir = os.path.join(out_dir, "png")
    os.makedirs(svg_dir, exist_ok=True)
    os.makedirs(png_dir, exist_ok=True)

    # Всегда сохраняем base_font.ttf / base_font.otf: либо копия исходника, либо собранный базовый шрифт
    saved_base_name = ""
    saved_base_origin = base_font_origin
    eff_base = base_font_path or (source_font_path if source_type == "font" else None)
    if eff_base and os.path.isfile(eff_base):
        bf_ext = os.path.splitext(eff_base)[1].lower()
        if bf_ext not in {".ttf", ".otf"}:
            bf_ext = ".ttf"
        saved_base_name = f"base_font{bf_ext}"
        dst_bf = os.path.join(out_dir, saved_base_name)
        if os.path.abspath(eff_base) != os.path.abspath(dst_bf):
            shutil.copy2(eff_base, dst_bf)
        if not saved_base_origin:
            saved_base_origin = "source_font"
    elif assembled_font_path and os.path.isfile(assembled_font_path):
        bf_ext = os.path.splitext(assembled_font_path)[1].lower()
        if bf_ext not in {".ttf", ".otf"}:
            bf_ext = ".ttf"
        saved_base_name = f"base_font{bf_ext}"
        dst_bf = os.path.join(out_dir, saved_base_name)
        if os.path.abspath(assembled_font_path) != os.path.abspath(dst_bf):
            shutil.copy2(assembled_font_path, dst_bf)
        if not saved_base_origin:
            saved_base_origin = "generated_from_images"

    # Открываем base_font для экспорта оригинальных глифов в SVG (если он есть)
    tt_base = None
    base_cmap: Dict[int, str] = {}
    base_gset = None
    if eff_base and os.path.isfile(eff_base):
        try:
            tt_base = TTFont(eff_base)
            base_cmap = tt_base.getBestCmap() or {}
            base_gset = tt_base.getGlyphSet()
        except Exception as e:
            log(f"[предупреждение] Не удалось открыть {eff_base} для экспорта оригинальных SVG: {e}")
            tt_base = None

    ov_map = {ch: p for ch, p in (svg_overrides or {}).items() if ch in CHAR_TO_ID and p and os.path.isfile(p)}
    ex_svgs = existing_glyph_svgs or {}

    glyphs_manifest: Dict[str, Dict[str, object]] = {}
    n_orig = 0
    n_gen = 0

    for ch in ALL_LATIN:
        cp = ord(ch)
        tag = _safe_char_file_tag(ch)
        svg_rel = f"svg/{tag}.svg"
        png_rel = f"png/{tag}.png"
        dst_svg = os.path.join(out_dir, svg_rel)
        dst_png = os.path.join(out_dir, png_rel)

        src_kind = ""
        has_svg = False
        has_png = False

        if ch in ov_map:
            if os.path.abspath(ov_map[ch]) != os.path.abspath(dst_svg):
                shutil.copy2(ov_map[ch], dst_svg)
            has_svg = True
            src_kind = "generated"
        elif ch in ex_svgs and os.path.isfile(ex_svgs[ch]):
            if os.path.abspath(ex_svgs[ch]) != os.path.abspath(dst_svg):
                shutil.copy2(ex_svgs[ch], dst_svg)
            has_svg = True
            src_kind = "project_svg"
        elif ch in selected_samples and ch in grouped_svgs:
            chosen_idx = selected_samples[ch]
            cand_svg = dict(grouped_svgs[ch]).get(chosen_idx)
            if cand_svg and os.path.isfile(cand_svg):
                if os.path.abspath(cand_svg) != os.path.abspath(dst_svg):
                    shutil.copy2(cand_svg, dst_svg)
                has_svg = True
                src_kind = "generated"
        elif ch in real_letters_png and os.path.isfile(real_letters_png[ch]):
            if tt_base is not None and base_gset is not None and cp in base_cmap:
                has_svg = _export_font_glyph_to_svg(base_gset, base_cmap[cp], dst_svg)
            elif potrace_bin:
                # Векторизуем оригинальную картинку в SVG через potrace при отсутствии исходного TTF
                try:
                    cs, vb = vectorize_png_to_contours(real_letters_png[ch], potrace_bin, turdsize=10, blur_radius=blur_radius)
                    if cs:
                        vb_w, vb_h = float(vb[0]), float(vb[1])
                        d_parts = []
                        for c in cs:
                            for op in c:
                                k = op[0]
                                if k == "M":
                                    d_parts.append(f"M {op[1][0]:.2f} {op[1][1]:.2f}")
                                elif k == "L":
                                    d_parts.append(f"L {op[1][0]:.2f} {op[1][1]:.2f}")
                                elif k == "C":
                                    d_parts.append(f"C {op[1][0]:.2f} {op[1][1]:.2f} {op[2][0]:.2f} {op[2][1]:.2f} {op[3][0]:.2f} {op[3][1]:.2f}")
                                elif k == "Z":
                                    d_parts.append("Z")
                        if d_parts:
                            with open(dst_svg, "w", encoding="utf-8") as f:
                                f.write(
                                    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {vb_w:.2f} {vb_h:.2f}" '
                                    f'width="{vb_w:.2f}" height="{vb_h:.2f}">\n  <path d="{" ".join(d_parts)}" fill="black" />\n</svg>\n'
                                )
                            has_svg = True
                except Exception:
                    pass
            src_kind = "original"

        # Готовим PNG для каждого глифа (для оригиналов копируем реальный PNG, иначе рендерим SVG)
        if src_kind == "original" and ch in real_letters_png and os.path.isfile(real_letters_png[ch]):
            if os.path.abspath(real_letters_png[ch]) != os.path.abspath(dst_png):
                shutil.copy2(real_letters_png[ch], dst_png)
            has_png = True
        elif has_svg:
            has_png = _render_char_png_from_svg(dst_svg, dst_png, fill_rule=fill_rule, size=CANVAS_SIZE)

        if not has_svg and not has_png:
            continue

        if src_kind == "original":
            n_orig += 1
        else:
            n_gen += 1

        entry: Dict[str, object] = {
            "file_tag": tag,
            "char_id": CHAR_TO_ID[ch],
            "unicode": cp,
            "source": src_kind or "generated",
            "svg": svg_rel if has_svg else "",
            "png": png_rel if has_png else "",
        }
        if has_svg:
            entry["svg_sha256"] = _sha256_file(dst_svg)
        if has_png:
            entry["png_sha256"] = _sha256_file(dst_png)
        glyphs_manifest[ch] = entry

    # Сохраняем любые дополнительные Unicode-глифы проекта вне активного алфавита (цифры, знаки, Ёё и т. д.)
    for cp in sorted(set((extra_svgs_cp or {}).keys()) | set((extra_pngs_cp or {}).keys())):
        ch_x = chr(cp)
        if ch_x in glyphs_manifest:
            continue
        tag = _unicode_file_tag(cp)
        svg_rel = f"svg/{tag}.svg"
        png_rel = f"png/{tag}.png"
        dst_svg = os.path.join(out_dir, svg_rel)
        dst_png = os.path.join(out_dir, png_rel)
        has_svg = False
        has_png = False
        src_svg = (extra_svgs_cp or {}).get(cp, "")
        src_png = (extra_pngs_cp or {}).get(cp, "")
        if src_svg and os.path.isfile(src_svg):
            if os.path.abspath(src_svg) != os.path.abspath(dst_svg):
                shutil.copy2(src_svg, dst_svg)
            has_svg = True
        if src_png and os.path.isfile(src_png):
            if os.path.abspath(src_png) != os.path.abspath(dst_png):
                shutil.copy2(src_png, dst_png)
            has_png = True
        elif has_svg:
            has_png = _render_char_png_from_svg(dst_svg, dst_png, fill_rule=fill_rule, size=CANVAS_SIZE)
        if not has_svg and not has_png:
            continue
        n_orig += 1
        entry_x: Dict[str, object] = {
            "file_tag": tag,
            "unicode": cp,
            "source": "project_extra",
            "svg": svg_rel if has_svg else "",
            "png": png_rel if has_png else "",
        }
        if has_svg:
            entry_x["svg_sha256"] = _sha256_file(dst_svg)
        if has_png:
            entry_x["png_sha256"] = _sha256_file(dst_png)
        glyphs_manifest[ch_x] = entry_x

    # При --homoglyphs strict|extended дублируем найденные латинские карточки в кириллические U+XXXX
    hg_pairs_exp = get_homoglyph_pairs(homoglyphs_mode)
    if hg_pairs_exp:
        for src_ch, dst_ch in hg_pairs_exp:
            if src_ch not in glyphs_manifest:
                continue
            if dst_ch in glyphs_manifest and not homoglyphs_overwrite:
                continue
            src_entry = glyphs_manifest[src_ch]
            dst_cp = ord(dst_ch)
            dst_tag = _unicode_file_tag(dst_cp)
            dst_svg_rel = f"svg/{dst_tag}.svg"
            dst_png_rel = f"png/{dst_tag}.png"
            dst_svg_abs = os.path.join(out_dir, dst_svg_rel)
            dst_png_abs = os.path.join(out_dir, dst_png_rel)
            has_svg = False
            has_png = False
            src_svg_rel = str(src_entry.get("svg") or "")
            src_png_rel = str(src_entry.get("png") or "")
            if src_svg_rel:
                src_svg_abs = os.path.join(out_dir, src_svg_rel)
                if os.path.isfile(src_svg_abs):
                    if os.path.abspath(src_svg_abs) != os.path.abspath(dst_svg_abs):
                        shutil.copy2(src_svg_abs, dst_svg_abs)
                    has_svg = True
            if src_png_rel:
                src_png_abs = os.path.join(out_dir, src_png_rel)
                if os.path.isfile(src_png_abs):
                    if os.path.abspath(src_png_abs) != os.path.abspath(dst_png_abs):
                        shutil.copy2(src_png_abs, dst_png_abs)
                    has_png = True
            if not has_svg and not has_png:
                continue
            if dst_ch not in glyphs_manifest:
                n_gen += 1
            entry_hg: Dict[str, object] = {
                "file_tag": dst_tag,
                "unicode": dst_cp,
                "source": "homoglyph",
                "homoglyph_from": _unicode_file_tag(src_ch),
                "svg": dst_svg_rel if has_svg else "",
                "png": dst_png_rel if has_png else "",
            }
            if has_svg:
                entry_hg["svg_sha256"] = _sha256_file(dst_svg_abs)
            if has_png:
                entry_hg["png_sha256"] = _sha256_file(dst_png_abs)
            glyphs_manifest[dst_ch] = entry_hg

    if tt_base is not None:
        tt_base.close()

    if preview_path and os.path.isfile(preview_path):
        dst_prev = os.path.join(out_dir, "candidates_preview.png")
        if os.path.abspath(preview_path) != os.path.abspath(dst_prev):
            shutil.copy2(preview_path, dst_prev)

    if specimen_path and os.path.isfile(specimen_path):
        dst_spec = os.path.join(out_dir, "font_specimen.png")
        if os.path.abspath(specimen_path) != os.path.abspath(dst_spec):
            shutil.copy2(specimen_path, dst_spec)

    manifest_data: Dict[str, object] = {
        "format": "dvf2_font_project_v2",
        "naming_scheme": "unicode",
        "family_name": family_name,
        "script_mode": ACTIVE_SCRIPT,
        "char_num": len(ALL_LATIN),
        "charset": ALL_LATIN,
        "base_font": saved_base_name,
        "base_font_origin": saved_base_origin,
        "fill_rule": fill_rule,
        "glyphs": glyphs_manifest,
    }
    manifest_out = os.path.join(out_dir, "manifest.json")
    with open(manifest_out, "w", encoding="utf-8") as f:
        json.dump(manifest_data, f, ensure_ascii=False, indent=2)

    return {
        "manifest_path": manifest_out,
        "base_font": saved_base_name,
        "exported_original": n_orig,
        "exported_generated": n_gen,
        "total": n_orig + n_gen,
    }


def patch_base_font_in_place(
    base_font_path: str,
    output_path: str,
    replacement_svgs: Dict[object, str],
    replacement_pngs: Optional[Dict[object, str]] = None,
    potrace_bin: str = "",
    blur_radius: float = 0.0,
    homoglyphs_mode: str = "none",
    homoglyphs_overwrite: bool = False,
) -> Tuple[int, int, int]:
    """
    Заменяет/добавляет только указанные глифы непосредственно в base_font.ttf,
    бережно сохраняя ВСЕ остальные глифы (цифры, пунктуацию, символы), кернинг (kern/GPOS),
    GSUB/GDEF, точные метрики (ascent/descent/lineGap/unitsPerEm) и advanceWidth/lsb нетронутых букв.
    Возвращает (kept_alpha, replaced_or_added_alpha, preserved_other).
    """
    import copy
    from fontTools.pens.boundsPen import BoundsPen
    from fontTools.pens.cu2quPen import Cu2QuPen
    from fontTools.pens.ttGlyphPen import TTGlyphPen
    from fontTools.ttLib import TTFont

    tt = TTFont(base_font_path)
    if "glyf" not in tt:
        tt.close()
        raise ValueError("In-place замена поддерживается только для TrueType (.ttf) с таблицей glyf.")

    upm = int(tt["head"].unitsPerEm)
    hhea = tt["hhea"]
    ascent = int(hhea.ascent)
    descent = int(hhea.descent)
    cmap_sub = tt.getBestCmap() or {}
    gset = tt.getGlyphSet()
    glyf_tbl = tt["glyf"]
    hmtx = tt["hmtx"]
    glyph_order = list(tt.getGlyphOrder())
    glyph_order_set = set(glyph_order)

    # Измеряем реальные высоты/базовую линию самого base_font.ttf (без пересчёта UPM!)
    cap_samples, x_samples, base_samples = [], [], []
    for ch in LATIN_UPPER:
        cp = ord(ch)
        if cp in cmap_sub and cmap_sub[cp] in gset:
            bp = BoundsPen(gset)
            gset[cmap_sub[cp]].draw(bp)
            if bp.bounds:
                cap_samples.append(bp.bounds[3] - bp.bounds[1])
                base_samples.append(bp.bounds[1])
    x_pool = [c for c in LATIN_LOWER if c not in ACTIVE_ASCENDERS and c not in ACTIVE_DESCENDERS and c not in ACTIVE_TALL_LOWER] or list(LATIN_LOWER)
    for ch in x_pool:
        cp = ord(ch)
        if cp in cmap_sub and cmap_sub[cp] in gset:
            bp = BoundsPen(gset)
            gset[cmap_sub[cp]].draw(bp)
            if bp.bounds:
                x_samples.append(bp.bounds[3] - bp.bounds[1])

    cap_h = float(np.median(cap_samples)) if cap_samples else float(upm) * 0.70
    x_h = float(np.median(x_samples)) if x_samples else cap_h * 0.72
    cap_base_y = float(np.median(base_samples)) if base_samples else 0.0
    lsb_default = float(upm) * 0.052

    alpha_cps = {ord(c) for c in ALL_LATIN}
    orig_alpha_cps = {cp for cp in cmap_sub if cp in alpha_cps}
    preserved_other = sum(1 for cp in cmap_sub if cp not in alpha_cps and cp != 32)

    png_map = replacement_pngs or {}
    replaced_cps = set()
    replaced_count = 0

    def _target_box(ch: str) -> Tuple[float, float]:
        if ch.isupper():
            return cap_h, cap_base_y
        if ch in ACTIVE_DESCENDERS:
            return (cap_h * 0.92 if ch == "j" else (x_h + cap_h * 0.24)), (cap_base_y - cap_h * 0.24)
        if ch in ACTIVE_ASCENDERS:
            return cap_h * 0.98, cap_base_y
        if ch in ACTIVE_TALL_LOWER:
            return cap_h * 0.90, cap_base_y
        return x_h, cap_base_y

    def _insert_glyph(ch: str, contours: List[List[Tuple]], adv: int) -> None:
        nonlocal replaced_count
        cp = ord(ch)
        tt_pen = TTGlyphPen(None)
        q_pen = Cu2QuPen(tt_pen, max_err=1.0, reverse_direction=False)
        draw_contours_to_pen(contours, q_pen)
        new_glyph = tt_pen.glyph()

        if cp in cmap_sub and cmap_sub[cp] in glyf_tbl:
            # Перезаписываем на месте — сохраняем имя глифа, чтобы НЕ сломать kern/GPOS/GSUB!
            gname = cmap_sub[cp]
        else:
            cand = ch if (ch.isascii() and ch.isalnum()) else f"uni{cp:04X}"
            gname = cand if cand not in glyph_order_set else f"uni{cp:04X}"
            if gname in glyph_order_set:
                n_s = 1
                while f"{gname}_{n_s}" in glyph_order_set:
                    n_s += 1
                gname = f"{gname}_{n_s}"
            glyph_order.append(gname)
            glyph_order_set.add(gname)
            # Добавляем codepoint во все подходящие Unicode-подтаблицы cmap
            for tbl in tt["cmap"].tables:
                if tbl.isUnicode():
                    if tbl.format == 4 and cp > 0xFFFF:
                        continue
                    tbl.cmap[cp] = gname
            cmap_sub[cp] = gname

        glyf_tbl[gname] = new_glyph
        if getattr(new_glyph, "numberOfContours", 0) > 0:
            new_glyph.recalcBounds(glyf_tbl)
            lsb_val = int(max(-32768, min(32767, int(new_glyph.xMin))))
        else:
            lsb_val = int(round(lsb_default))
        hmtx.metrics[gname] = (int(max(120, min(65535, adv))), lsb_val)
        replaced_cps.add(cp)
        replaced_count += 1

    norm_svgs: Dict[int, str] = {}
    for k_svg, p_svg in replacement_svgs.items():
        if p_svg and os.path.isfile(p_svg):
            norm_svgs[ord(k_svg) if isinstance(k_svg, str) else int(k_svg)] = p_svg
    norm_pngs: Dict[int, str] = {}
    for k_png, p_png in png_map.items():
        if p_png and os.path.isfile(p_png):
            norm_pngs[ord(k_png) if isinstance(k_png, str) else int(k_png)] = p_png

    all_target_cps = sorted(set(norm_svgs.keys()) | set(norm_pngs.keys()))
    for cp in all_target_cps:
        ch = chr(cp)
        if cp in norm_svgs:
            t_h, b_y = _target_box(ch) if (ch.isupper() or ch.islower()) else (cap_h, cap_base_y)
            contours, adv = _svg_to_font_contours(norm_svgs[cp], b_y, t_h, lsb_default, outer_ccw=False)
            if contours:
                _insert_glyph(ch, contours, adv)
        elif cp in norm_pngs and potrace_bin:
            cs, vb = vectorize_png_to_contours(norm_pngs[cp], potrace_bin, turdsize=10, blur_radius=blur_radius)
            bb = contours_bbox(cs)
            if bb is None:
                continue
            x0, y0, x1, y1 = bb
            bw, bh = max(x1 - x0, 1e-3), max(y1 - y0, 1e-3)
            t_h, b_y = _target_box(ch) if (ch.isupper() or ch.islower()) else (cap_h, cap_base_y)
            sc = t_h / bh
            transformed = []
            for c in cs:
                nc = []
                for op in c:
                    k = op[0]
                    if k in ("M", "L"):
                        nc.append((k, ((op[1][0] - x0) * sc + lsb_default, (y1 - op[1][1]) * sc + b_y)))
                    elif k == "C":
                        nc.append(("C", *[((p[0] - x0) * sc + lsb_default, (y1 - p[1]) * sc + b_y) for p in op[1:]]))
                    elif k == "Z":
                        nc.append(("Z",))
                transformed.append(nc)
            transformed = normalize_winding(transformed, outer_ccw=False)
            adv = int(round(max(180.0, bw * sc + lsb_default * 2.0)))
            _insert_glyph(ch, transformed, adv)

    # Опциональное копирование латинских омоглифов в кириллические ячейки
    hg_pairs = get_homoglyph_pairs(homoglyphs_mode)
    hg_applied: List[Tuple[str, str]] = []
    if hg_pairs:
        for src_ch, dst_ch in hg_pairs:
            src_cp, dst_cp = ord(src_ch), ord(dst_ch)
            if src_cp not in cmap_sub or cmap_sub[src_cp] not in glyf_tbl:
                continue
            if dst_cp in cmap_sub and not homoglyphs_overwrite:
                continue
            src_gn = cmap_sub[src_cp]
            if dst_cp in cmap_sub and cmap_sub[dst_cp] in glyf_tbl:
                dst_gn = cmap_sub[dst_cp]
            else:
                base_gn = f"uni{dst_cp:04X}"
                dst_gn = base_gn
                n_s = 1
                while dst_gn in glyph_order_set:
                    dst_gn = f"{base_gn}_{n_s}"
                    n_s += 1
                glyph_order.append(dst_gn)
                glyph_order_set.add(dst_gn)
                for tbl in tt["cmap"].tables:
                    if tbl.isUnicode():
                        if tbl.format == 4 and dst_cp > 0xFFFF:
                            continue
                        tbl.cmap[dst_cp] = dst_gn
                cmap_sub[dst_cp] = dst_gn
            glyf_tbl[dst_gn] = copy.deepcopy(glyf_tbl[src_gn])
            hmtx.metrics[dst_gn] = tuple(hmtx.metrics[src_gn])
            hg_applied.append((src_ch, dst_ch))
        if hg_applied:
            log(f"      Омоглифы латиница->кириллица ({homoglyphs_mode}): {len(hg_applied)} ({', '.join(f'{d}←{s}' for s, d in hg_applied)})")

    tt.setGlyphOrder(glyph_order)

    # Обновляем numGlyphs и границы OS/2 только если новые глифы вышли за исходный диапазон
    global_ymin = float(descent)
    global_ymax = float(ascent)
    for gn in glyph_order:
        g_obj = glyf_tbl[gn]
        if getattr(g_obj, "numberOfContours", 0) > 0:
            if not hasattr(g_obj, "yMin"):
                g_obj.recalcBounds(glyf_tbl)
            if g_obj.yMin < global_ymin:
                global_ymin = float(g_obj.yMin)
            if g_obj.yMax > global_ymax:
                global_ymax = float(g_obj.yMax)
    if "OS/2" in tt:
        os2 = tt["OS/2"]
        os2.usWinAscent = int(max(int(getattr(os2, "usWinAscent", ascent)), math.ceil(global_ymax), 1))
        os2.usWinDescent = int(max(int(getattr(os2, "usWinDescent", abs(descent))), math.ceil(max(0.0, -global_ymin)), 1))

    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)
    tt.save(output_path)
    tt.close()

    kept_alpha = len(orig_alpha_cps - replaced_cps)
    return kept_alpha, replaced_count, preserved_other


def _detect_cli_lang() -> str:
    """Выбирает язык CLI-справки по переменным среды терминала (LC_ALL/LC_MESSAGES/LANG; по умолчанию 'ru')."""
    for env_key in ("LC_ALL", "LC_MESSAGES", "LANG"):
        val = (os.environ.get(env_key) or "").strip().lower()
        if not val or val in ("c", "posix"):
            continue
        if val.startswith("en"):
            return "en"
        if val.startswith("ru"):
            return "ru"
    return "ru"


_CLI_HELP: Dict[str, Dict[str, str]] = {
    "ru": {
        "description": "Локальная CLI-утилита извлечения, сборки и восстановления шрифтов (латиница / кириллица) на базе DeepVecFont-v2 + fontTools.",
        "epilog": (
            "Примеры запуска:\n"
            "  # 1. Извлечь распознанные буквы из сканов в папку (БЕЗ нейросети, без --ckpt):\n"
            "  python dvf2_font_restore_cli.py -i ./scans -o ./my_font --script cyrillic\n\n"
            "  # 2. Собрать шрифт из папки с Unicode-файлами (svg/U+XXXX.svg, png/U+XXXX.png):\n"
            "  python dvf2_font_restore_cli.py -i ./my_font -o my_font.ttf\n\n"
            "  # 3. Догенерировать отсутствующие буквы через чекпоинт:\n"
            "  python dvf2_font_restore_cli.py -i ./my_font -o my_font.ttf --ckpt 80_2800.ckpt\n\n"
            "  # 4. Только превью font_specimen.png:\n"
            "  python dvf2_font_restore_cli.py -i ./my_font -o preview.png\n"
        ),
        "input": "Путь к шрифту (.ttf/.otf), папке проекта (svg/+png/+manifest.json), папке с изображениями или одному изображению.",
        "output": "Выход: .ttf/.otf (сборка шрифта), .png (только font_specimen.png) или папка (экспорт svg/U+XXXX.svg, png/U+XXXX.png, manifest.json и base_font.ttf).",
        "ckpt": "Путь к чекпоинту DeepVecFont-v2. Без --ckpt нейросеть НЕ запускается (только извлечение/сборка). С --ckpt догенерируются только отсутствующие символы.",
        "script": "Целевой алфавит: auto (по чекпоинту; если неоднозначно — ошибка), latin (52) или cyrillic (64/66). Для сканов в режиме cyrillic латинские двойники сохраняются в U+04xx.",
        "charset_file": "Пользовательский UTF-8 файл с последовательностью символов чекпоинта (переопределяет --script).",
        "char_num": "Явное число символов чекпоинта (например 64 для кириллицы без Ёё или 66 с Ёё; 0 = авто).",
        "repo_dir": "Папка репозитория deepvecfont-v2 (автоматически клонируется при запуске --ckpt, если её нет).",
        "no_clone": "Не клонировать репозиторий автоматически.",
        "work_dir": "Рабочая папка для промежуточных PNG, кандидатов, предпросмотра и selection.json.",
        "font_name": "Имя семейства выходного шрифта (по умолчанию берётся из имени --output).",
        "search_mode": "Зона поиска текста для картинок (по умолчанию bottom).",
        "ocr_conf": "Порог уверенности EasyOCR (по умолчанию 0.35).",
        "blur": "Небольшое размытие PNG перед векторизацией potrace (по умолчанию 0.0).",
        "n_samples": "Сколько вариантов (сэмплов) генерировать на каждую букву (по умолчанию 10).",
        "ref_nshot": "Число эталонных букв (0 = автоопределение по чекпоинту; для 600.ckpt = 4, для 80_2800.ckpt = 8).",
        "refs": "Явный выбор эталонных букв через запятую, например: E,O,A,S.",
        "fill_rule": "Правило заливки SVG при превью и автоотборе (по умолчанию nonzero, как в SVG/TTF).",
        "svg_variant": "Какие SVG показывать из вывода DVF2: refined (по умолчанию), wo_refine или both.",
        "max_seq_len": "Необязательный --max_seq_len для test_few_shot.py (0 = по умолчанию в скрипте модели).",
        "cpu": "Принудительно использовать CPU вместо GPU.",
        "potrace": "Явный путь к исполняемому файлу potrace.",
        "pick": "Ручная замена сэмплов для выбранных букв, например: B=3,g=5,Q=1.",
        "selection": "Путь к JSON-файлу с выбранными индексами сэмплов (по умолчанию <work-dir>/selection.json).",
        "repack_only": "Пропустить OCR и первичный инференс DeepVecFont-v2 — пересобрать шрифт из уже готовых SVG.",
        "interactive": "Интерактивный диалог перерисовки и замены отдельных букв (включая оригинальные).",
        "refine": "Список букв для интерактивной перегенерации (например: a,g,B или а,б,д). Включает --interactive.",
        "num_quads": "Сколько разных наборов эталонов показывать в интерактивном режиме (по умолчанию 4).",
        "quad_samples": "Сколько сэмплов генерировать на каждый набор эталонов в интерактивном режиме (по умолчанию 4).",
        "custom_refs": "Свои наборы эталонов через ';', например: 'O,C,R,D;b,o,d,c' или для 8-shot кириллицы: 'А,В,Н,О,а,д,к,о'.",
        "homoglyphs": "Копировать латинские омоглифы в кириллические ячейки Unicode и файлы U+XXXX (none = выкл., strict = 18 точных совпадений, extended = + k/Ё/ё/І/Ї/Ј/Ѕ).",
        "homoglyphs_overwrite": "Разрешить перезапись уже существующих кириллических глифов при использовании --homoglyphs.",
        "candidates": "Выгрузить все SVG/PNG кандидаты в папку candidates/U+XXXX_<символ>/ (требует --ckpt): 'all' = только отсутствующие, либо явный набор символов (напр. Aaf — можно включая уже существующие, без перезаписи оригиналов).",
        "save_svg_zip": "Дополнительно упаковать все сгенерированные SVG в <work-dir>/deepvecfont_v2_results.zip.",
    },
    "en": {
        "description": "Local CLI tool for extracting, assembling, and restoring fonts (Latin / Cyrillic) powered by DeepVecFont-v2 + fontTools.",
        "epilog": (
            "Usage examples:\n"
            "  # 1. Extract recognized glyphs from scans into a project folder (NO neural net, no --ckpt):\n"
            "  python dvf2_font_restore_cli.py -i ./scans -o ./my_font --script cyrillic\n\n"
            "  # 2. Assemble a font from a folder using Unicode filenames (svg/U+XXXX.svg, png/U+XXXX.png):\n"
            "  python dvf2_font_restore_cli.py -i ./my_font -o my_font.ttf\n\n"
            "  # 3. Generate missing glyphs using a checkpoint:\n"
            "  python dvf2_font_restore_cli.py -i ./my_font -o my_font.ttf --ckpt 80_2800.ckpt\n\n"
            "  # 4. Preview specimen only (font_specimen.png):\n"
            "  python dvf2_font_restore_cli.py -i ./my_font -o preview.png\n"
        ),
        "input": "Path to a font (.ttf/.otf), project folder (svg/+png/+manifest.json), image folder, or single image.",
        "output": "Output: .ttf/.otf (build font), .png (font_specimen.png only), or folder (export svg/U+XXXX.svg, png/U+XXXX.png, manifest.json, and base_font.ttf).",
        "ckpt": "Path to a DeepVecFont-v2 checkpoint. Without --ckpt the neural network is NOT run (extract/assemble only). With --ckpt only missing glyphs are generated.",
        "script": "Target alphabet: auto (from checkpoint; exits with an error if ambiguous), latin (52), or cyrillic (64/66). For scans in cyrillic mode, Latin lookalikes are saved under U+04xx.",
        "charset_file": "Custom UTF-8 file defining the exact checkpoint character sequence (overrides --script).",
        "char_num": "Explicit checkpoint character count (e.g. 64 for Cyrillic without Yo/yo, or 66 with Yo/yo; 0 = auto).",
        "repo_dir": "Path to the deepvecfont-v2 repository (auto-cloned when running with --ckpt if missing).",
        "no_clone": "Disable automatic repository cloning.",
        "work_dir": "Working directory for intermediate PNGs, candidates, previews, and selection.json.",
        "font_name": "Output font family name (defaults to the stem/name of --output).",
        "search_mode": "Text search region for images (default: bottom).",
        "ocr_conf": "EasyOCR confidence threshold (default: 0.35).",
        "blur": "Slight Gaussian blur on PNGs before potrace vectorization (default: 0.0).",
        "n_samples": "Number of candidate samples to generate per glyph (default: 10).",
        "ref_nshot": "Number of reference glyphs (0 = auto-detect from checkpoint; 4 for 600.ckpt, 8 for 80_2800.ckpt).",
        "refs": "Explicit comma-separated reference glyphs, e.g. E,O,A,S.",
        "fill_rule": "SVG fill rule for previews and scoring (default: nonzero, matching SVG/TTF).",
        "svg_variant": "Which SVG variant to read from DVF2 output: refined (default), wo_refine, or both.",
        "max_seq_len": "Optional --max_seq_len passed to test_few_shot.py (0 = model script default).",
        "cpu": "Force CPU execution instead of GPU.",
        "potrace": "Explicit path to the potrace executable.",
        "pick": "Manual sample overrides for selected glyphs, e.g. B=3,g=5,Q=1.",
        "selection": "Path to JSON file with selected sample indices (default: <work-dir>/selection.json).",
        "repack_only": "Skip OCR and initial DeepVecFont-v2 inference — rebuild font from existing SVGs.",
        "interactive": "Interactive prompt to regenerate and replace individual glyphs (including originals).",
        "refine": "Comma-separated glyphs to regenerate interactively (e.g. a,g,B or а,б,д). Enables --interactive.",
        "num_quads": "How many distinct reference sets to show in interactive mode (default: 4).",
        "quad_samples": "How many samples to generate per reference set in interactive mode (default: 4).",
        "custom_refs": "Custom reference sets separated by ';', e.g. 'O,C,R,D;b,o,d,c' or for 8-shot Cyrillic: 'А,В,Н,О,а,д,к,о'.",
        "homoglyphs": "Copy Latin homoglyphs into Cyrillic Unicode slots and U+XXXX files (none = off, strict = 18 exact matches, extended = + k/Ё/ё/І/Ї/Ј/Ѕ).",
        "homoglyphs_overwrite": "Allow overwriting existing Cyrillic glyphs when using --homoglyphs.",
        "candidates": "Export all SVG/PNG candidate variants into candidates/U+XXXX_<char>/ (requires --ckpt): 'all' = missing glyphs only, or explicit characters (e.g. Aaf — existing glyphs allowed without overwriting originals).",
        "save_svg_zip": "Additionally archive all generated SVGs into <work-dir>/deepvecfont_v2_results.zip.",
    },
}


def build_arg_parser() -> argparse.ArgumentParser:
    lang = _detect_cli_lang()
    h = _CLI_HELP[lang]
    p = argparse.ArgumentParser(
        description=h["description"],
        epilog=h["epilog"],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("-i", "--input", required=True, help=h["input"])
    p.add_argument("-o", "--output", required=True, help=h["output"])
    p.add_argument("--ckpt", default="", help=h["ckpt"])
    p.add_argument("--script", choices=["auto", "latin", "cyrillic"], default="auto", help=h["script"])
    p.add_argument("--charset-file", default="", help=h["charset_file"])
    p.add_argument("--char-num", type=int, default=0, help=h["char_num"])
    p.add_argument("--repo-dir", default="./deepvecfont-v2", help=h["repo_dir"])
    p.add_argument("--no-clone", action="store_true", help=h["no_clone"])
    p.add_argument("--work-dir", default="./dvf2_work", help=h["work_dir"])
    p.add_argument("--font-name", default="", help=h["font_name"])
    p.add_argument("--search-mode", choices=["full", "bottom", "top", "center"], default="bottom", help=h["search_mode"])
    p.add_argument("--ocr-conf", type=float, default=0.35, help=h["ocr_conf"])
    p.add_argument("--blur", type=float, default=0.0, help=h["blur"])
    p.add_argument("--n-samples", type=int, default=10, help=h["n_samples"])
    p.add_argument("--ref-nshot", type=int, default=0, help=h["ref_nshot"])
    p.add_argument("--refs", default="", help=h["refs"])
    p.add_argument("--fill-rule", choices=["evenodd", "nonzero"], default="nonzero", help=h["fill_rule"])
    p.add_argument("--svg-variant", choices=["refined", "wo_refine", "both"], default="refined", help=h["svg_variant"])
    p.add_argument("--max-seq-len", type=int, default=0, help=h["max_seq_len"])
    p.add_argument("--cpu", action="store_true", help=h["cpu"])
    p.add_argument("--potrace", default="", help=h["potrace"])
    p.add_argument("--pick", default="", help=h["pick"])
    p.add_argument("--selection", default="", help=h["selection"])
    p.add_argument("--repack-only", action="store_true", help=h["repack_only"])
    p.add_argument("--interactive", action="store_true", help=h["interactive"])
    p.add_argument("--refine", default="", help=h["refine"])
    p.add_argument("--num-quads", type=int, default=4, help=h["num_quads"])
    p.add_argument("--quad-samples", type=int, default=4, help=h["quad_samples"])
    p.add_argument("--custom-refs", default="", help=h["custom_refs"])
    p.add_argument("--homoglyphs", choices=["none", "strict", "extended"], default="none", help=h["homoglyphs"])
    p.add_argument("--homoglyphs-overwrite", action="store_true", help=h["homoglyphs_overwrite"])
    p.add_argument("--candidates", default="", help=h["candidates"])
    p.add_argument("--save-svg-zip", action="store_true", help=h["save_svg_zip"])
    return p

def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)

    src_path = os.path.abspath(args.input)
    out_mode, out_path = resolve_output_mode(args.output)
    work_dir = os.path.abspath(args.work_dir)
    os.makedirs(work_dir, exist_ok=True)

    src_type = detect_source_type(src_path)
    if src_type == "folder" and is_project_folder(src_path):
        src_type = "project"
    if src_type not in {"folder", "image", "font", "project"}:
        raise SystemExit(f"[ошибка] Неподдерживаемый или отсутствующий вход: {src_path} ({src_type})")

    if out_mode == "font":
        family_name = args.font_name.strip() or Path(out_path).stem
    elif out_mode == "folder":
        family_name = args.font_name.strip() or Path(out_path).name
    else:
        family_name = args.font_name.strip() or (Path(src_path).stem if src_type != "project" else Path(src_path).name)

    project_info: Optional[Dict[str, object]] = load_project_folder(src_path) if src_type == "project" else None
    base_font_path: Optional[str] = (
        str(project_info["base_font_path"])
        if project_info and project_info.get("base_font_path")
        else (src_path if src_type == "font" else None)
    )

    letters_dir = os.path.join(work_dir, "my_letters")
    blocks_dir = os.path.join(work_dir, "cropped_blocks")
    selection_path = os.path.abspath(args.selection) if args.selection else os.path.join(work_dir, "selection.json")
    overrides_path = os.path.join(work_dir, "selection_overrides.json")
    preview_path = os.path.join(work_dir, "candidates_preview.png")
    specimen_path = out_path if out_mode == "preview" else os.path.join(work_dir, "font_specimen.png")
    state_path = os.path.join(work_dir, "run_state.json")

    want_interactive = bool(args.interactive or args.refine.strip())
    ckpt_explicit = bool((args.ckpt or "").strip())

    # Загружаем сохранённое состояние (для --repack-only) и определяем активный алфавит (латиница / кириллица / custom)
    state: Dict[str, object] = {}
    if args.repack_only:
        if not os.path.isfile(state_path):
            raise SystemExit(f"[ошибка] Для --repack-only не найден {state_path}. Сначала выполните полный запуск.")
        with open(state_path, "r", encoding="utf-8") as f:
            state = json.load(f)

    if ckpt_explicit:
        ckpt_path = os.path.abspath(args.ckpt)
    elif args.repack_only and state.get("ckpt_path"):
        ckpt_path = str(state["ckpt_path"])
    else:
        ckpt_path = ""
    has_ckpt = bool(ckpt_path)

    cand_mode, cand_raw_chars = parse_candidates_arg(args.candidates)
    if cand_mode != "none" and not has_ckpt:
        raise SystemExit(
            "[ошибка] Для генерации вариантов (--candidates) требуется указать чекпоинт через --ckpt <файл>."
        )
    if has_ckpt and not os.path.isfile(ckpt_path):
        raise SystemExit(f"[ошибка] Файл весов (чекпоинт) не найден: {ckpt_path}")

    ckpt_meta = detect_ckpt_meta(ckpt_path, default_nshot=4) if (has_ckpt and os.path.isfile(ckpt_path)) else {"ref_nshot": 4, "char_num": None}
    proj_char_num = project_info.get("char_num") if project_info else None
    effective_char_num = (
        args.char_num
        if args.char_num > 0
        else (ckpt_meta.get("char_num") or (proj_char_num if isinstance(proj_char_num, int) else None) or state.get("ckpt_char_num"))
    )
    if args.script != "auto":
        saved_script = args.script
    elif not has_ckpt and project_info and project_info.get("script_mode"):
        saved_script = str(project_info["script_mode"])
    elif args.repack_only:
        saved_script = str(state.get("script_mode", "auto"))
    else:
        saved_script = "auto"

    eff_charset_file = args.charset_file or (str(state.get("charset_file", "")) if args.repack_only else "")
    resolved_script = resolve_script_mode(
        saved_script,
        ckpt_path or (base_font_path or ""),
        effective_char_num if isinstance(effective_char_num, int) else None,
        charset_file=eff_charset_file,
        has_ckpt=has_ckpt,
    )
    configure_active_charset(
        script_mode=resolved_script,
        ckpt_char_num=effective_char_num if isinstance(effective_char_num, int) else None,
        charset_file=eff_charset_file,
    )
    if ACTIVE_SCRIPT != "latin":
        ckpt_lbl = os.path.basename(ckpt_path) if ckpt_path else "без чекпоинта"
        log(f"[алфавит] Режим: {ACTIVE_SCRIPT} ({len(ALL_LATIN)} символов) | чекпоинт: {ckpt_lbl}")

    # Для project-режима potrace нужен только если есть PNG без соответствующего SVG
    project_glyphs: Dict[str, object] = resolve_project_glyphs(project_info) if project_info else {}
    proj_glyph_svgs: Dict[str, str] = dict(project_glyphs.get("glyph_svgs") or {})  # type: ignore[arg-type]
    proj_png_only: Dict[str, str] = dict(project_glyphs.get("png_only_chars") or {})  # type: ignore[arg-type]
    proj_glyph_pngs: Dict[str, str] = dict(project_glyphs.get("glyph_pngs") or {})  # type: ignore[arg-type]
    proj_untouched_orig = set(project_glyphs.get("untouched_originals") or set())  # type: ignore[arg-type]
    proj_glyph_svgs_cp: Dict[int, str] = dict(project_glyphs.get("glyph_svgs_cp") or {})  # type: ignore[arg-type]
    proj_glyph_pngs_cp: Dict[int, str] = dict(project_glyphs.get("glyph_pngs_cp") or {})  # type: ignore[arg-type]
    proj_png_only_cp: Dict[int, str] = dict(project_glyphs.get("png_only_cp") or {})  # type: ignore[arg-type]
    proj_untouched_orig_cp = set(project_glyphs.get("untouched_orig_cp") or set())  # type: ignore[arg-type]

    cand_chars: List[str] = []
    if cand_mode == "chars":
        invalid_cand = [c for c in cand_raw_chars if c not in CHAR_TO_ID]
        if invalid_cand:
            log(f"[candidates] Символы вне активного алфавита ({ACTIVE_SCRIPT}, {len(ALL_LATIN)}): {''.join(invalid_cand)} — пропуск.")
        cand_chars = [c for c in cand_raw_chars if c in CHAR_TO_ID]
        if not cand_chars:
            raise SystemExit(
                f"[ошибка] В --candidates нет ни одного символа активного алфавита ({ACTIVE_SCRIPT})."
            )

    need_potrace = (
        src_type in {"folder", "image"}
        or (src_type == "project" and bool(proj_png_only_cp))
        or (out_mode == "folder" and src_type in {"folder", "image"})
    )
    potrace_bin = find_potrace(args.potrace or None) if need_potrace else ""
    if not potrace_bin and args.potrace:
        potrace_bin = args.potrace

    overrides = parse_pick_arg(args.pick)
    if args.selection and os.path.isfile(selection_path):
        with open(selection_path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        for k, v in loaded.items():
            if k in CHAR_TO_ID and k not in overrides:
                overrides[k] = int(v)
    elif args.repack_only and os.path.isfile(selection_path):
        with open(selection_path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        for k, v in loaded.items():
            if k in CHAR_TO_ID and k not in overrides:
                overrides[k] = int(v)

    svg_overrides: Dict[str, str] = {}
    if os.path.isfile(overrides_path) and src_type != "project":
        try:
            with open(overrides_path, "r", encoding="utf-8") as f:
                loaded_ov = json.load(f)
            for k, v in loaded_ov.items():
                if k in CHAR_TO_ID and isinstance(v, str) and os.path.isfile(v):
                    svg_overrides[k] = v
        except Exception:
            pass

    svgs_dir = ""
    found_letters: Dict[str, str] = {}
    missing_chars: List[str] = []
    cand_extra_chars: List[str] = []
    repo_dir = os.path.abspath(args.repo_dir)
    temp_ttf = os.path.join(work_dir, "dvf2_input.ttf")

    if src_type == "project":
        log(
            f"[проект] Папка глифов: {src_path} | SVG: {len(proj_glyph_svgs)} | PNG без SVG: {len(proj_png_only)} | "
            f"base_font: {os.path.basename(base_font_path) if base_font_path else 'нет'}"
        )
        # Если --ckpt НЕ указан — чистая сборка из имеющихся SVG (и PNG fallback), без нейросети!
        existing_covered = set(proj_glyph_svgs.keys()) | set(proj_png_only.keys())
        missing_chars = [ch for ch in ALL_LATIN if ch not in existing_covered]

        # Готовим found_letters (для референсов и превью) из имеющихся PNG/SVG проекта
        found_letters = dict(proj_glyph_pngs)
        if not ckpt_explicit:
            log("      Флаг --ckpt не задан — выполняю чистую сборку из имеющихся SVG/PNG без запуска DeepVecFont-v2.")
        else:
            if not os.path.isfile(ckpt_path):
                raise SystemExit(f"[ошибка] Файл весов (чекпоинт) не найден: {ckpt_path}")
            cand_extra_chars = [c for c in cand_chars if c not in missing_chars]
            dvf2_targets = sorted(set(missing_chars) | set(cand_extra_chars), key=lambda c: CHAR_TO_ID[c])
            if not dvf2_targets:
                log(f"      Все {len(ALL_LATIN)} букв активного алфавита ({ACTIVE_SCRIPT}) уже есть в папке проекта — догенерация не требуется.")
            else:
                repo_dir = ensure_dvf2_repo(args.repo_dir, auto_clone=not args.no_clone)
                # Строим входной temp_ttf из base_font.ttf (с заменой отредактированных SVG) или из SVG/PNG проекта
                os.makedirs(letters_dir, exist_ok=True)
                for ch, svg_p in proj_glyph_svgs.items():
                    if ch not in found_letters:
                        out_p = os.path.join(letters_dir, f"{_safe_char_file_tag(ch)}.png")
                        if _render_char_png_from_svg(svg_p, out_p, fill_rule=args.fill_rule, size=CANVAS_SIZE):
                            found_letters[ch] = out_p
                seed_src_ttf = os.path.join(work_dir, "_project_seed.ttf")
                if base_font_path and os.path.splitext(base_font_path)[1].lower() == ".ttf":
                    edited_svgs_for_seed = {ch: p for ch, p in proj_glyph_svgs.items() if ch not in proj_untouched_orig}
                    if edited_svgs_for_seed or proj_png_only:
                        patch_base_font_in_place(
                            base_font_path=base_font_path,
                            output_path=seed_src_ttf,
                            replacement_svgs=edited_svgs_for_seed,
                            replacement_pngs=proj_png_only,
                            potrace_bin=potrace_bin,
                            blur_radius=args.blur,
                        )
                        prepare_complete_latin_ttf(seed_src_ttf, temp_ttf)
                    else:
                        prepare_complete_latin_ttf(base_font_path, temp_ttf)
                else:
                    assemble_final_font(
                        output_path=seed_src_ttf,
                        family_name=family_name,
                        source_type="folder",
                        source_font_path=None,
                        real_letters_png=proj_png_only,
                        grouped_svgs={},
                        selected_samples={},
                        potrace_bin=potrace_bin,
                        blur_radius=args.blur,
                        svg_overrides=proj_glyph_svgs,
                    )
                    prepare_complete_latin_ttf(seed_src_ttf, temp_ttf)

                if missing_chars:
                    log(f"      Догенерация отсутствующих букв ({len(missing_chars)}): {''.join(missing_chars)}")
                if cand_extra_chars:
                    log(f"      Генерация вариантов для существующих букв (--candidates, без замены оригиналов): {''.join(cand_extra_chars)}")
                explicit_refs = [c.strip() for c in args.refs.replace(" ", ",").split(",") if c.strip()] if args.refs.strip() else None
                svgs_dir = run_dvf2_pipeline(
                    repo_dir=repo_dir,
                    ckpt_path=ckpt_path,
                    temp_ttf_path=temp_ttf,
                    valid_chars=sorted(existing_covered, key=lambda c: CHAR_TO_ID[c]),
                    real_letters_png=found_letters,
                    n_samples=args.n_samples,
                    max_seq_len=args.max_seq_len,
                    ref_nshot_limit=args.ref_nshot,
                    explicit_refs=explicit_refs,
                    use_cpu=args.cpu,
                    target_chars=dvf2_targets,
                )
    elif args.repack_only:
        found_letters = state["found_letters"]  # type: ignore[assignment]
        svgs_dir = str(state["svgs_dir"])
        missing_chars = list(state["missing_chars"])  # type: ignore[arg-type]
        repo_dir = str(state.get("repo_dir", os.path.abspath(args.repo_dir)))
        temp_ttf = str(state.get("temp_ttf", os.path.join(work_dir, "dvf2_input.ttf")))
        log(f"[repack] Пересборка из готовых SVG: {svgs_dir}")
        if svg_overrides:
            log(f"      Применяются интерактивные замены ({len(svg_overrides)}): {''.join(svg_overrides.keys())}")
    else:
        for d in (letters_dir, blocks_dir):
            if os.path.exists(d):
                shutil.rmtree(d)
            os.makedirs(d, exist_ok=True)

        if src_type in {"folder", "image"}:
            found_letters = extract_letters_from_images(
                src_path,
                src_type,
                letters_dir,
                blocks_dir,
                search_mode=args.search_mode,
                ocr_conf=args.ocr_conf,
                use_cpu=args.cpu,
                homoglyphs_mode=args.homoglyphs,
            )
        else:
            found_letters, _ = inspect_input_font(src_path, letters_dir)

        if not has_ckpt:
            log("[режим без --ckpt] Нейросеть DeepVecFont-v2 не запускается — экспортируются/собираются только распознанные символы.")
            missing_chars = []
            svgs_dir = ""
        else:
            repo_dir = ensure_dvf2_repo(args.repo_dir, auto_clone=not args.no_clone)
            temp_ttf = os.path.join(work_dir, "dvf2_input.ttf")
            if src_type in {"folder", "image"}:
                build_dvf2_input_ttf(found_letters, temp_ttf, potrace_bin, blur_radius=args.blur)
            else:
                prepare_complete_latin_ttf(src_path, temp_ttf)

            missing_chars = [ch for ch in ALL_LATIN if ch not in found_letters]
            cand_extra_chars = [c for c in cand_chars if c not in missing_chars]
            dvf2_targets = sorted(set(missing_chars) | set(cand_extra_chars), key=lambda c: CHAR_TO_ID[c])
            if not dvf2_targets:
                log(f"Все {len(ALL_LATIN)} букв активного алфавита ({ACTIVE_SCRIPT}) уже присутствуют! Первичная генерация не требуется.")
                svgs_dir = ""
            else:
                if missing_chars:
                    log(f"      Будет сгенерировано отсутствующих букв: {len(missing_chars)} ({''.join(missing_chars)})")
                if cand_extra_chars:
                    log(f"      Генерация вариантов для существующих букв (--candidates, без замены оригиналов): {''.join(cand_extra_chars)}")
                explicit_refs = [c.strip() for c in args.refs.replace(" ", ",").split(",") if c.strip()] if args.refs.strip() else None
                svgs_dir = run_dvf2_pipeline(
                    repo_dir=repo_dir,
                    ckpt_path=ckpt_path,
                    temp_ttf_path=temp_ttf,
                    valid_chars=list(found_letters.keys()),
                    real_letters_png=found_letters,
                    n_samples=args.n_samples,
                    max_seq_len=args.max_seq_len,
                    ref_nshot_limit=args.ref_nshot,
                    explicit_refs=explicit_refs,
                    use_cpu=args.cpu,
                    target_chars=dvf2_targets if cand_extra_chars else None,
                )
            if args.save_svg_zip:
                zip_base = os.path.join(work_dir, "deepvecfont_v2_results")
                shutil.make_archive(zip_base, "zip", os.path.dirname(svgs_dir))
                log(f"      Архив всех SVG сохранён: {zip_base}.zip")

        with open(state_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "source_path": src_path,
                    "source_type": src_type,
                    "found_letters": found_letters,
                    "missing_chars": missing_chars,
                    "svgs_dir": svgs_dir,
                    "script_mode": ACTIVE_SCRIPT,
                    "charset_file": eff_charset_file,
                    "ckpt_char_num": effective_char_num if isinstance(effective_char_num, int) else len(ALL_LATIN),
                    "ckpt_path": ckpt_path,
                    "repo_dir": repo_dir,
                    "temp_ttf": temp_ttf,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

    grouped_svgs: Dict[str, List[Tuple[int, str]]] = {}
    selected: Dict[str, int] = {}
    generated_preview_path = ""
    if svgs_dir and os.path.isdir(svgs_dir) and (missing_chars or cand_extra_chars):
        grouped_svgs = discover_candidate_svgs(svgs_dir, variant=args.svg_variant)
        if missing_chars:
            ref_density = measure_reference_ink_density(list(found_letters.values()))
            selected, scores, masks_cache = score_and_select_candidates(grouped_svgs, missing_chars, ref_density, overrides, fill_rule=args.fill_rule)
            with open(selection_path, "w", encoding="utf-8") as f:
                json.dump(selected, f, ensure_ascii=False, indent=2)
            save_candidates_preview(grouped_svgs, missing_chars, selected, scores, masks_cache, preview_path, fill_rule=args.fill_rule)
            generated_preview_path = preview_path
            log(f"      Контактный лист кандидатов: {preview_path}")
            log(f"      Выбранные сэмплы записаны в: {selection_path}")

    if cand_mode != "none" and grouped_svgs:
        export_cand_chars = list(missing_chars) if cand_mode == "all" else list(cand_chars)
        if export_cand_chars:
            cand_root = resolve_candidates_root(out_mode, out_path)
            c_res = export_candidates_folder(
                candidates_root=cand_root,
                grouped_svgs=grouped_svgs,
                target_chars=export_cand_chars,
                fill_rule=args.fill_rule,
                svg_variant=args.svg_variant,
            )
            log(
                f"      Кандидаты выгружены в: {cand_root} "
                f"(символов: {c_res['chars']}, SVG: {c_res['svgs']}, PNG: {c_res['pngs']})"
            )
        else:
            log("      [candidates] Нет отсутствующих символов для выгрузки (--candidates all).")

    # Собираем итоговый набор SVG (для project-режима или обычной сборки)
    def _build_font_to_target(target_font_path: str) -> Tuple[int, int, int]:
        if src_type == "project":
            repl_svgs_cp: Dict[object, str] = {}
            # 1) Редактированные (или новые) SVG из папки проекта — любые Unicode codepoint (U+XXXX)
            for cp, p in proj_glyph_svgs_cp.items():
                if cp in proj_untouched_orig_cp:
                    continue
                repl_svgs_cp[cp] = p
            # 2) Только что догенерированные DVF2 SVG
            for ch, s_idx in selected.items():
                cand_p = dict(grouped_svgs.get(ch, [])).get(s_idx)
                if cand_p and os.path.isfile(cand_p):
                    repl_svgs_cp[ord(ch)] = cand_p
            # 3) Интерактивные замены
            for ch, p in svg_overrides.items():
                if p and os.path.isfile(p):
                    repl_svgs_cp[ord(ch)] = p

            if base_font_path and os.path.splitext(base_font_path)[1].lower() == ".ttf" and os.path.splitext(target_font_path)[1].lower() == ".ttf":
                return patch_base_font_in_place(
                    base_font_path=base_font_path,
                    output_path=target_font_path,
                    replacement_svgs=repl_svgs_cp,
                    replacement_pngs=proj_png_only_cp,
                    potrace_bin=potrace_bin,
                    blur_radius=args.blur,
                    homoglyphs_mode=args.homoglyphs,
                    homoglyphs_overwrite=args.homoglyphs_overwrite,
                )
            # Fallback (например, вывод в .otf или нет base_font.ttf)
            merged_ov = dict(proj_glyph_svgs)
            for cp_k, p_k in repl_svgs_cp.items():
                ch_k = chr(int(cp_k))
                if ch_k in CHAR_TO_ID:
                    merged_ov[ch_k] = p_k
            extra_cp = {cp_k: p_k for cp_k, p_k in proj_glyph_svgs_cp.items() if chr(cp_k) not in CHAR_TO_ID}
            return assemble_final_font(
                output_path=target_font_path,
                family_name=family_name,
                source_type="font" if base_font_path else "folder",
                source_font_path=base_font_path,
                real_letters_png=proj_png_only,
                grouped_svgs=grouped_svgs,
                selected_samples=selected,
                potrace_bin=potrace_bin,
                blur_radius=args.blur,
                svg_overrides=merged_ov,
                homoglyphs_mode=args.homoglyphs,
                homoglyphs_overwrite=args.homoglyphs_overwrite,
                extra_svgs_cp=extra_cp,
            )
        return assemble_final_font(
            output_path=target_font_path,
            family_name=family_name,
            source_type=src_type,
            source_font_path=src_path if src_type == "font" else None,
            real_letters_png=found_letters,
            grouped_svgs=grouped_svgs,
            selected_samples=selected,
            potrace_bin=potrace_bin,
            blur_radius=args.blur,
            svg_overrides=svg_overrides,
            homoglyphs_mode=args.homoglyphs,
            homoglyphs_overwrite=args.homoglyphs_overwrite,
        )

    script_lbl = "кириллица" if ACTIVE_SCRIPT == "cyrillic" else ("алфавит" if ACTIVE_SCRIPT == "custom" else "латиница")
    font_target_path = out_path if out_mode == "font" else os.path.join(work_dir, "_smart_tmp.ttf")

    log(
        f"[6/6] Сборка {'итогового шрифта' if out_mode == 'font' else 'временного шрифта для превью/экспорта'} "
        f"(fontTools{' + in-place base_font.ttf' if (src_type == 'project' and base_font_path) else ''}) ..."
    )
    kept_lat, gen_lat, kept_other = _build_font_to_target(font_target_path)
    save_specimen_preview(font_target_path, specimen_path, title=f"{family_name} | {script_lbl}: {kept_lat} исх. + {gen_lat} доб./зам. | прочих глифов: {kept_other}")

    if out_mode == "preview":
        try:
            if os.path.isfile(font_target_path):
                os.remove(font_target_path)
        except OSError:
            pass
        log(f"Готово! Сохранено превью (font_specimen): {out_path}")
        log(f"  • Исходные буквы ({script_lbl}): {kept_lat} | Сгенерировано/заменено: {gen_lat} | Сохранено цифр/знаков/прочих: {kept_other}")
    elif out_mode == "folder":
        exp_res = export_project_folder(
            out_dir=out_path,
            family_name=family_name,
            source_type=src_type,
            source_font_path=src_path if src_type == "font" else None,
            base_font_path=base_font_path,
            real_letters_png=found_letters,
            grouped_svgs=grouped_svgs,
            selected_samples=selected,
            svg_overrides=svg_overrides,
            existing_glyph_svgs=proj_glyph_svgs if src_type == "project" else None,
            preview_path=generated_preview_path,
            specimen_path=specimen_path,
            fill_rule=args.fill_rule,
            potrace_bin=potrace_bin,
            blur_radius=args.blur,
            assembled_font_path=font_target_path,
            base_font_origin="source_font" if base_font_path else "generated_from_images",
            homoglyphs_mode=args.homoglyphs,
            homoglyphs_overwrite=args.homoglyphs_overwrite,
            extra_svgs_cp=proj_glyph_svgs_cp if src_type == "project" else None,
            extra_pngs_cp=proj_glyph_pngs_cp if src_type == "project" else None,
        )
        try:
            if os.path.isfile(font_target_path):
                os.remove(font_target_path)
        except OSError:
            pass
        log(f"Готово! Экспортирована папка проекта: {out_path}")
        log(
            f"  • Глифы: {exp_res['total']} (исх.: {exp_res['exported_original']}, доб./изм.: {exp_res['exported_generated']}) | "
            f"base_font: {exp_res['base_font'] or 'нет'}"
        )
        log(f"  • Сборка шрифта из папки: python {os.path.basename(__file__)} -i \"{out_path}\" -o \"{family_name}.ttf\"")
    else:
        log(f"Готово! Сохранено: {out_path}")
        log(f"  • Исходные буквы ({script_lbl}): {kept_lat} | Сгенерировано/заменено: {gen_lat} | Сохранено цифр/знаков/прочих: {kept_other}")
        log(f"  • Образец шрифта: {specimen_path}")

    if want_interactive:
        if not ckpt_path or not os.path.isfile(ckpt_path):
            raise SystemExit(f"[ошибка] Для интерактивной перегенерации не найден чекпоинт: {ckpt_path or '(не указан --ckpt)'}")
        if not os.path.isfile(temp_ttf):
            if base_font_path:
                prepare_complete_latin_ttf(base_font_path, temp_ttf)
            elif src_type in {"folder", "image"}:
                build_dvf2_input_ttf(found_letters, temp_ttf, potrace_bin, blur_radius=args.blur)
        repo_dir = ensure_dvf2_repo(repo_dir, auto_clone=not args.no_clone)
        svg_overrides = run_interactive_refinement(
            repo_dir=repo_dir,
            ckpt_path=ckpt_path,
            temp_ttf_path=temp_ttf,
            found_letters=found_letters,
            out_path=font_target_path,
            family_name=family_name,
            src_type="font" if base_font_path else src_type,
            src_path=base_font_path or src_path,
            grouped_svgs=grouped_svgs,
            selected_samples=selected,
            svg_overrides=svg_overrides,
            overrides_path=overrides_path,
            specimen_path=specimen_path,
            work_dir=work_dir,
            potrace_bin=potrace_bin,
            blur_radius=args.blur,
            fill_rule=args.fill_rule,
            max_seq_len=args.max_seq_len,
            ref_nshot_limit=args.ref_nshot,
            use_cpu=args.cpu,
            initial_letters_raw=args.refine,
            num_quads=args.num_quads,
            quad_samples=args.quad_samples,
            custom_refs_raw=args.custom_refs,
            svg_variant=args.svg_variant,
            homoglyphs_mode=args.homoglyphs,
            homoglyphs_overwrite=args.homoglyphs_overwrite,
        )
        if out_mode == "folder":
            export_project_folder(
                out_dir=out_path,
                family_name=family_name,
                source_type=src_type,
                source_font_path=src_path if src_type == "font" else None,
                base_font_path=base_font_path,
                real_letters_png=found_letters,
                grouped_svgs=grouped_svgs,
                selected_samples=selected,
                svg_overrides=svg_overrides,
                existing_glyph_svgs=proj_glyph_svgs if src_type == "project" else None,
                preview_path=generated_preview_path,
                specimen_path=specimen_path,
                fill_rule=args.fill_rule,
                potrace_bin=potrace_bin,
                blur_radius=args.blur,
                assembled_font_path=font_target_path,
                base_font_origin="source_font" if base_font_path else "generated_from_images",
                homoglyphs_mode=args.homoglyphs,
                homoglyphs_overwrite=args.homoglyphs_overwrite,
                extra_svgs_cp=proj_glyph_svgs_cp if src_type == "project" else None,
                extra_pngs_cp=proj_glyph_pngs_cp if src_type == "project" else None,
            )
            try:
                if os.path.isfile(font_target_path):
                    os.remove(font_target_path)
            except OSError:
                pass
        elif out_mode == "preview":
            try:
                if os.path.isfile(font_target_path):
                    os.remove(font_target_path)
            except OSError:
                pass
    else:
        if missing_chars and svgs_dir:
            log("  • Чтобы заменить любой сэмпл из текущего прогона:")
            log(f"    python {os.path.basename(__file__)} -i \"{src_path}\" -o \"{out_path}\" --work-dir \"{work_dir}\" --pick B=2,g=4 --repack-only")
        if out_mode == "font":
            log("  • Чтобы экспортировать редактируемую папку (svg/, png/, base_font.ttf):")
            log(f"    python {os.path.basename(__file__)} -i \"{src_path}\" -o \"{Path(out_path).stem}_project\" --work-dir \"{work_dir}\" --repack-only")
        if has_ckpt:
            log("  • Чтобы интерактивно перерисовать отдельные буквы (в т.ч. оригинальные):")
            log(f"    python {os.path.basename(__file__)} -i \"{src_path}\" -o \"{out_path}\" --work-dir \"{work_dir}\" --repack-only --interactive")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
