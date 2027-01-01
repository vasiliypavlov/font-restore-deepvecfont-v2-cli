#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Универсальный процедурный генератор строчных букв (Latin a-z, Cyrillic а-я, ё),
цифр (0-9) и знаков препинания/пунктуации методом донорской сборки (kitbashing)
из существующих заглавных глифов (U+0041..U+005A, U+0410..U+042F, U+0401).

Поддерживает:
  • Прямой вход в виде папки проекта (например Pamela_Colman_Smith_font) ИЛИ подпапки png/.
  • Кириллицу (33 буквы: а-я, ё) и латиницу (26 букв: a-z) — по отдельности, вместе или пропустить (--script auto|latin|cyrillic|both|none).
  • Цифры (0-9) и знаки препинания/типографики (42 глифа) из донорских O/О, H/Н, X/Х, S, N и текстуры штриха (--symbols all|digits|punct|none).
  • Внутренний 4x-суперсэмплинг (по умолчанию 512px) с компенсацией толщины штриха:
    сохраняет засечки и контраст даже при входе 128x128.
  • Безопасную работу с кириллическими путями на Windows (np.fromfile / cv2.imencode).
  • Превью-листы с настоящей отрисовкой кириллицы и символов (Pillow + TTF) и линиями метрик.
  • По умолчанию включён режим --symbols all, а уже существующие исходные цифры и знаки во входной папке не перезаписываются без флага --overwrite; сгенерировать только их можно командой python kitbash_lowercase.py -i Pamela_Colman_Smith_font -o ./out --script none --symbols all. 
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


LATIN_UPPER = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
LATIN_LOWER = "abcdefghijklmnopqrstuvwxyz"
CYR_UPPER = "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"
CYR_LOWER = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
DIGITS = "0123456789"
PUNCT_CHARS = ".,:;!?-–—_…'\"“”„«»()[]{}/\\|+=×*$%#@&№§<>~^"

# Взаимные визуальные двойники (для поиска базовых примитивов, если часть букв отсутствует)
HOMOGLYPH_MAP: Dict[str, str] = {
    "A": "А", "B": "В", "C": "С", "E": "Е", "H": "Н",
    "K": "К", "M": "М", "O": "О", "P": "Р", "T": "Т",
    "X": "Х", "Y": "У",
    "А": "A", "В": "B", "С": "C", "Е": "E", "Н": "H",
    "К": "K", "М": "M", "О": "O", "Р": "P", "Т": "T",
    "Х": "X", "У": "Y",
}

_HELP_TEXT: Dict[str, Dict[str, str]] = {
    "ru": {
        "desc": "Процедурный генератор строчных букв (a-z, а-я, ё), цифр (0-9) и пунктуации методом донорской сборки из заглавных U+XXXX.png.",
        "epilog": (
            "Примеры:\n"
            "  python kitbash_lowercase.py -i Pamela_Colman_Smith_font -o ./out_full\n"
            "  python kitbash_lowercase.py -i Pamela_Colman_Smith_font/png -o ./out_cyr --script cyrillic --copy-caps\n"
            "  python kitbash_lowercase.py -i ./latin_caps -o ./out_sym --script none --symbols all\n"
        ),
        "input": "Папка с U+XXXX.png или корень папки проекта (автоматически использует подпапку png/).",
        "output": "Папка для сохранения сгенерированных U+XXXX.png и превью (по умолчанию ./lowercase_out).",
        "script": "Набор букв: auto (по найденным заглавным), latin (a-z), cyrillic (а-я, ё), both или none.",
        "symbols": "Дополнительная генерация: all (цифры и пунктуация), digits (0-9), punct (знаки) или none.",
        "overwrite": "Перезаписывать цифры и знаки, даже если их исходные U+XXXX.png уже есть во входной папке.",
        "style": "Стиль кириллицы: classic (настоящие строчные а, б, е, р, у, ф, д) или smallcaps (уменьшенные прописные с выносными).",
        "x_ratio": "Отношение x-height к высоте заглавных (по умолчанию 0.70).",
        "w_scale": "Базовый коэффициент ширины строчных относительно заглавных (по умолчанию 0.74; книжная плотность ~0.72–0.75).",
        "work_size": "Внутреннее разрешение сборки/суперсэмплинга в px (по умолчанию 512).",
        "out_size": "Размер выходных PNG в px (0 = сохранить размер входных PNG, например 128).",
        "copy_caps": "Также скопировать исходные заглавные U+XXXX.png в выходную папку.",
        "smooth": "Сохранять мягкое сглаживание (grayscale) вместо жёсткого бинарного порога.",
    },
    "en": {
        "desc": "Procedural kitbash generator for lowercase letters (a-z, а-я, ё), digits (0-9), and punctuation from uppercase U+XXXX.png.",
        "epilog": (
            "Examples:\n"
            "  python kitbash_lowercase.py -i Pamela_Colman_Smith_font -o ./out_full\n"
            "  python kitbash_lowercase.py -i Pamela_Colman_Smith_font/png -o ./out_cyr --script cyrillic --copy-caps\n"
            "  python kitbash_lowercase.py -i ./latin_caps -o ./out_sym --script none --symbols all\n"
        ),
        "input": "Folder with U+XXXX.png or project root folder (auto-uses png/ subfolder if present).",
        "output": "Output directory for generated U+XXXX.png and preview sheets (default: ./lowercase_out).",
        "script": "Letter script: auto (from detected caps), latin (a-z), cyrillic (а-я, ё), both, or none.",
        "symbols": "Extra glyphs: all (digits + punctuation), digits (0-9), punct (punctuation/symbols), or none.",
        "overwrite": "Overwrite digits and punctuation even if their U+XXXX.png already exists in the input folder.",
        "style": "Cyrillic style: classic (true lowercase а, б, е, р, у, ф, д) or smallcaps (compensated small caps with descenders).",
        "x_ratio": "Ratio of x-height to cap height (default: 0.70).",
        "w_scale": "Base horizontal width ratio for lowercase relative to caps (default: 0.74; book density ~0.72–0.75).",
        "work_size": "Internal supersampling canvas size in px (default: 512).",
        "out_size": "Output PNG size in px (0 = keep input PNG size, e.g. 128).",
        "copy_caps": "Also copy source uppercase U+XXXX.png files into the output folder.",
        "smooth": "Save antialiased grayscale output instead of strict binary threshold.",
    },
}


def _detect_cli_lang() -> str:
    for env_key in ("LC_ALL", "LC_MESSAGES", "LANG"):
        val = (os.environ.get(env_key) or "").strip().lower()
        if not val or val in ("c", "posix"):
            continue
        if val.startswith("en"):
            return "en"
        if val.startswith("ru"):
            return "ru"
    return "ru"


def read_image_unicode(path: str, flags: int = cv2.IMREAD_GRAYSCALE) -> Optional[np.ndarray]:
    if not os.path.isfile(path):
        return None
    try:
        data = np.fromfile(path, dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, flags)
    except Exception:
        return None


def write_image_unicode(path: str, img: np.ndarray) -> bool:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        return False
    buf.tofile(path)
    return True


def resolve_input_png_dir(input_dir: str) -> str:
    """Если передан корень проекта с подпапкой png/, автоматически переключается на неё."""
    abs_in = os.path.abspath(input_dir)
    sub_png = os.path.join(abs_in, "png")
    if os.path.isdir(sub_png):
        try:
            if any(fn.lower().endswith(".png") for fn in os.listdir(sub_png)):
                return sub_png
        except OSError:
            pass
    return abs_in


def find_glyph_png(png_dir: str, ch: str) -> Optional[str]:
    """Ищет PNG глифа по Unicode-имени (U+XXXX.png, u+xxxx.png, uniXXXX.png)."""
    cp = ord(ch)
    hex_u = f"{cp:04X}"
    candidates = (
        f"U+{hex_u}.png",
        f"u+{hex_u}.png",
        f"U+{hex_u.lower()}.png",
        f"uni{hex_u}.png",
        f"uni{hex_u.lower()}.png",
    )
    for name in candidates:
        p = os.path.join(png_dir, name)
        if os.path.isfile(p):
            return p
    return None


def load_glyph_mask(path: str, target_size: Optional[int] = None) -> Tuple[Optional[np.ndarray], Tuple[int, int]]:
    """
    Загружает PNG и возвращает (бинарную маску 255=чернила/0=фон, (orig_h, orig_w)).
    При указании target_size выполняет качественный апскейл до квадрата target_size x target_size.
    """
    img = read_image_unicode(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None, (0, 0)
    orig_h, orig_w = img.shape[:2]
    if float(np.mean(img)) > 127.0:
        img = 255 - img
    if target_size and (orig_h != target_size or orig_w != target_size):
        # Сначала лёгкий апскейл в градациях серого, затем чистый порог — грани остаются плавными
        scale_up = target_size / float(max(orig_h, orig_w))
        interp = cv2.INTER_CUBIC if scale_up > 1.0 else cv2.INTER_AREA
        new_w = max(1, int(round(orig_w * scale_up)))
        new_h = max(1, int(round(orig_h * scale_up)))
        resized = cv2.resize(img, (new_w, new_h), interpolation=interp)
        canvas = np.zeros((target_size, target_size), dtype=np.uint8)
        y0 = (target_size - new_h) // 2
        x0 = (target_size - new_w) // 2
        canvas[y0:y0 + new_h, x0:x0 + new_w] = resized
        img = canvas
    _, mask = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
    return mask, (orig_h, orig_w)


def get_bbox(mask: np.ndarray) -> Tuple[int, int, int, int]:
    """Возвращает (x1, y1, x2, y2) ненулевых пикселей."""
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return 0, 0, mask.shape[1], mask.shape[0]
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def extract_crop(mask: np.ndarray, top_y: int, bot_y: int, clip_top: bool = True, clip_bot: bool = True) -> np.ndarray:
    """Вырезает глиф по вертикальным границам (опционально не обрезая выносные) и по X."""
    x1, y1, x2, y2 = get_bbox(mask)
    ty = max(y1, top_y) if clip_top else y1
    by = min(y2, bot_y) if clip_bot else y2
    if by <= ty:
        ty, by = y1, y2
    ty = max(0, min(mask.shape[0] - 1, ty))
    by = max(ty + 1, min(mask.shape[0], by))
    return mask[ty:by, x1:x2].copy()


def trim_mask(mask: np.ndarray) -> np.ndarray:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return mask
    return mask[int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1].copy()


def resize_and_compensate(
    part: np.ndarray,
    target_w: int,
    target_h: int,
    orig_stem: float,
    target_stem_ratio: float = 0.92,
) -> np.ndarray:
    """Масштабирует деталь и мягко компенсирует потерю толщины штриха."""
    if part is None or part.size == 0 or target_w <= 0 or target_h <= 0:
        return np.zeros((max(1, target_h), max(1, target_w)), dtype=np.uint8)

    h, w = part.shape
    scale_x = target_w / float(w)
    scale_y = target_h / float(h)

    interp = cv2.INTER_CUBIC if (scale_x > 1.0 or scale_y > 1.0) else cv2.INTER_AREA
    resized = cv2.resize(part, (target_w, target_h), interpolation=interp)

    pad = max(8, int(round(orig_stem * 0.75)))
    padded = cv2.copyMakeBorder(resized, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)

    avg_scale = (scale_x + scale_y) / 2.0
    new_stem = orig_stem * avg_scale
    desired_stem = orig_stem * target_stem_ratio
    diff = desired_stem - new_stem

    if diff > 1.2:
        k_size = max(3, int(round(diff)))
        if k_size % 2 == 0:
            k_size += 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
        padded = cv2.dilate(padded, kernel, iterations=1)

    _, padded = cv2.threshold(padded, 127, 255, cv2.THRESH_BINARY)
    return trim_mask(padded)


def place_on_canvas(canvas: np.ndarray, part: np.ndarray, x: float, y: float, align_bottom: bool = True) -> None:
    """Накладывает деталь на холст (по умолчанию выравнивает по нижней точке Y)."""
    if part is None or part.size == 0:
        return
    ph, pw = part.shape
    ch, cw = canvas.shape
    top = int(round(y - ph)) if align_bottom else int(round(y))
    left = int(round(x))

    src_y1 = max(0, -top)
    src_x1 = max(0, -left)
    dst_y1 = max(0, top)
    dst_x1 = max(0, left)

    copy_h = min(ph - src_y1, ch - dst_y1)
    copy_w = min(pw - src_x1, cw - dst_x1)

    if copy_h > 0 and copy_w > 0:
        roi = canvas[dst_y1:dst_y1 + copy_h, dst_x1:dst_x1 + copy_w]
        src = part[src_y1:src_y1 + copy_h, src_x1:src_x1 + copy_w]
        canvas[dst_y1:dst_y1 + copy_h, dst_x1:dst_x1 + copy_w] = np.maximum(roi, src)


def fuse_ink(canvas: np.ndarray, blur_radius: int = 3) -> np.ndarray:
    """Сплавляет стыки деталей с сохранением острых засечек и фактуры печати."""
    if blur_radius <= 0:
        return canvas
    k = blur_radius * 2 + 1
    blurred = cv2.GaussianBlur(canvas, (k, k), 0)
    _, fused = cv2.threshold(blurred, 124, 255, cv2.THRESH_BINARY)
    return fused


def measure_stem_width_from_glyph(mask: np.ndarray, top_y: int, bot_y: int, left_half_only: bool = False) -> float:
    """Измеряет толщину основного вертикального штриха через медиану длин непрерывных прогонов."""
    y1 = top_y + int((bot_y - top_y) * 0.25)
    y2 = top_y + int((bot_y - top_y) * 0.75)
    x1, _, x2, _ = get_bbox(mask)
    if left_half_only:
        x2 = x1 + max(1, (x2 - x1) // 2)
    runs: List[int] = []
    for y in range(max(0, y1), min(mask.shape[0], y2)):
        row = (mask[y, x1:x2] > 0).astype(np.uint8)
        if not np.any(row):
            continue
        cur = 0
        for v in row:
            if v:
                cur += 1
            elif cur > 0:
                runs.append(cur)
                cur = 0
                if left_half_only:
                    break
        if cur > 0:
            runs.append(cur)
    if not runs:
        return float(max(8, (bot_y - top_y) * 0.14))
    return float(np.median(runs))


def _trim_stem_right_overhang(crop: np.ndarray, stem_w: float) -> Tuple[np.ndarray, int, int]:
    """Определяет (shaft_x1, shaft_x2) основного вертикального ствола и отсекает лишние выступы справа."""
    ch, cw = crop.shape
    mid_band = crop[int(ch * 0.22):int(ch * 0.78), :]
    if mid_band.size == 0:
        return crop, 0, cw
    col_density = np.mean(mid_band > 0, axis=0)
    search_left = max(1, int(cw * 0.45))
    peak_idx = int(np.argmax(col_density[:search_left]))
    # Ищем левую и правую границу плотного ствола
    thr = max(0.50, float(col_density[peak_idx]) * 0.72)
    x1 = peak_idx
    while x1 > 0 and col_density[x1 - 1] >= thr:
        x1 -= 1
    x2 = peak_idx + 1
    while x2 < cw and col_density[x2] >= thr:
        x2 += 1
    # Ограничиваем ширину ствола разумными рамками вокруг stem_w
    max_w = max(4, int(round(stem_w * 1.18)))
    if x2 - x1 > max_w:
        cx_s = (x1 + x2) // 2
        x1 = max(0, cx_s - max_w // 2)
        x2 = min(cw, x1 + max_w)
    return crop, x1, x2


def extract_left_stem(mask: np.ndarray, top_y: int, bot_y: int, stem_w: float) -> np.ndarray:
    """Выделяет чистый левый вертикальный штрих с умеренными засечками из H/Н/П/Е/Г."""
    crop = extract_crop(mask, top_y, bot_y)
    _, sx1, sx2 = _trim_stem_right_overhang(crop, stem_w)
    pad_l = max(1, int(round(stem_w * 0.42)))
    pad_r = max(1, int(round(stem_w * 0.34)))
    cut_l = max(0, sx1 - pad_l)
    cut_r = min(crop.shape[1], sx2 + pad_r)
    stem = crop[:, cut_l:cut_r].copy()
    sh, sw_img = stem.shape
    rel_x1 = sx1 - cut_l
    rel_x2 = sx2 - cut_l
    # Удаляем остатки перекладины и слишком длинных внутренних засечек в средней части и по краям
    mid_y1 = int(sh * 0.16)
    mid_y2 = int(sh * 0.84)
    if rel_x2 < sw_img:
        stem[mid_y1:mid_y2, rel_x2:] = 0
    if rel_x1 > 0:
        stem[mid_y1:mid_y2, :rel_x1] = 0
    # Обрезаем чрезмерно длинный правый верхний/нижний выступ (например перекладину П/Е/Г)
    max_serif_r = min(sw_img, rel_x2 + max(2, int(round(stem_w * 0.34))))
    if max_serif_r < sw_img:
        stem[:, max_serif_r:] = 0
    return trim_mask(stem)


def extract_stem_shaft(raw_stem: np.ndarray, stem_w: float) -> np.ndarray:
    """Извлекает чистый центральный фрагмент ствола без засечек для плавного масштабирования."""
    sh, sw_img = raw_stem.shape
    _, sx1, sx2 = _trim_stem_right_overhang(raw_stem, stem_w)
    y1 = int(sh * 0.24)
    y2 = max(y1 + 4, int(sh * 0.76))
    shaft = raw_stem[y1:y2, max(0, sx1):min(sw_img, sx2)].copy()
    trimmed = trim_mask(shaft)
    if trimmed.size == 0 or trimmed.shape[1] < 2:
        w = max(4, int(round(stem_w * 0.90)))
        h = max(8, y2 - y1)
        return np.full((h, w), 255, dtype=np.uint8)
    return trimmed


def measure_thin_stroke_height(caps: Dict[str, np.ndarray], top_y: int, bot_y: int, stem_w: float) -> float:
    """Измеряет толщину тонкого горизонтального штриха (контраст шрифта) по О/O или перекладине Н/H."""
    runs: List[int] = []
    for ch in ("О", "O", "С", "C", "Н", "H"):
        m = caps.get(ch)
        if m is None:
            continue
        crop = extract_crop(m, top_y, bot_y)
        ch_h, ch_w = crop.shape
        x1 = int(ch_w * 0.38)
        x2 = max(x1 + 1, int(ch_w * 0.62))
        y_bands = [(0, int(ch_h * 0.35)), (int(ch_h * 0.65), ch_h)] if ch in ("О", "O", "С", "C") else [(int(ch_h * 0.32), int(ch_h * 0.68))]
        for yb1, yb2 in y_bands:
            for x in range(x1, min(ch_w, x2)):
                col = (crop[yb1:yb2, x] > 0).astype(np.uint8)
                cur = 0
                for v in col:
                    if v:
                        cur += 1
                    elif cur > 0:
                        if cur >= 2:
                            runs.append(cur)
                        cur = 0
                if cur >= 2:
                    runs.append(cur)
        if len(runs) >= 10:
            break
    if not runs:
        return float(max(3.0, stem_w * 0.44))
    val = float(np.median(runs))
    return float(max(stem_w * 0.34, min(stem_w * 0.56, val)))


def _cubic_bezier(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    p3: Tuple[float, float],
    steps: int = 96,
) -> List[Tuple[float, float]]:
    pts: List[Tuple[float, float]] = []
    for i in range(steps + 1):
        t = i / float(steps)
        u = 1.0 - t
        x = (u ** 3) * p0[0] + 3 * (u ** 2) * t * p1[0] + 3 * u * (t ** 2) * p2[0] + (t ** 3) * p3[0]
        y = (u ** 3) * p0[1] + 3 * (u ** 2) * t * p1[1] + 3 * u * (t ** 2) * p2[1] + (t ** 3) * p3[1]
        pts.append((x, y))
    return pts


def _stroke_broad_nib_bezier(
    canvas: np.ndarray,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    p3: Tuple[float, float],
    rx: float,
    ry: float,
    taper_end: float = 1.0,
    steps: int = 110,
) -> None:
    """Рисует гладкую кривую плоским пером (толстые вертикали rx, тонкие горизонтали ry)."""
    pts = _cubic_bezier(p0, p1, p2, p3, steps=steps)
    total = float(max(1, len(pts) - 1))
    for i, (x, y) in enumerate(pts):
        frac = i / total
        sc = 1.0 + (taper_end - 1.0) * (frac ** 2)
        ax = max(1, int(round(rx * sc)))
        ay = max(1, int(round(ry * sc)))
        cv2.ellipse(canvas, (int(round(x)), int(round(y))), (ax, ay), 0, 0, 360, 255, -1)


def _draw_serif_rect(canvas: np.ndarray, x1: float, x2: float, y1: float, y2: float) -> None:
    ch, cw = canvas.shape
    ix1 = max(0, min(cw - 1, int(round(x1))))
    ix2 = max(ix1 + 1, min(cw, int(round(x2))))
    iy1 = max(0, min(ch - 1, int(round(y1))))
    iy2 = max(iy1 + 1, min(ch, int(round(y2))))
    canvas[iy1:iy2, ix1:ix2] = 255


def _draw_textured_stem(
    canvas: np.ndarray,
    shaft: np.ndarray,
    cx: float,
    y_top: float,
    y_bot: float,
    width: float,
    thin_w: float,
    top_left_serif: float = 0.0,
    top_right_serif: float = 0.0,
    bot_left_serif: float = 0.0,
    bot_right_serif: float = 0.0,
) -> None:
    """Рисует ровный вертикальный ствол с текстурой исходного шрифта и аккуратными пропорциональными засечками."""
    w = max(4, int(round(width)))
    h = max(4, int(round(y_bot - y_top)))
    interp = cv2.INTER_CUBIC if (w > shaft.shape[1] or h > shaft.shape[0]) else cv2.INTER_AREA
    body = cv2.resize(shaft, (w, h), interpolation=interp)
    _, body = cv2.threshold(body, 118, 255, cv2.THRESH_BINARY)
    left = cx - w / 2.0
    right = left + w
    place_on_canvas(canvas, body, left, y_top, align_bottom=False)

    sh_h = max(3.0, thin_w * 0.90)
    # Верхняя засечка с мягким кронштейном
    if top_left_serif > 0 or top_right_serif > 0:
        sx1 = left - width * top_left_serif
        sx2 = right + width * top_right_serif
        _draw_serif_rect(canvas, sx1, sx2, y_top, y_top + sh_h)
        if top_left_serif > 0:
            pts = np.array([
                [int(round(left - width * min(top_left_serif, 0.25))), int(round(y_top + sh_h))],
                [int(round(left + 1)), int(round(y_top + sh_h))],
                [int(round(left + 1)), int(round(y_top + sh_h * 1.9))],
            ], dtype=np.int32)
            cv2.fillConvexPoly(canvas, pts, 255)
        if top_right_serif > 0:
            pts = np.array([
                [int(round(right + width * min(top_right_serif, 0.25))), int(round(y_top + sh_h))],
                [int(round(right - 1)), int(round(y_top + sh_h))],
                [int(round(right - 1)), int(round(y_top + sh_h * 1.9))],
            ], dtype=np.int32)
            cv2.fillConvexPoly(canvas, pts, 255)

    # Нижняя засечка с мягким кронштейном
    if bot_left_serif > 0 or bot_right_serif > 0:
        sx1 = left - width * bot_left_serif
        sx2 = right + width * bot_right_serif
        _draw_serif_rect(canvas, sx1, sx2, y_bot - sh_h, y_bot)
        if bot_left_serif > 0:
            pts = np.array([
                [int(round(left - width * min(bot_left_serif, 0.25))), int(round(y_bot - sh_h))],
                [int(round(left + 1)), int(round(y_bot - sh_h))],
                [int(round(left + 1)), int(round(y_bot - sh_h * 1.9))],
            ], dtype=np.int32)
            cv2.fillConvexPoly(canvas, pts, 255)
        if bot_right_serif > 0:
            pts = np.array([
                [int(round(right + width * min(bot_right_serif, 0.25))), int(round(y_bot - sh_h))],
                [int(round(right - 1)), int(round(y_bot - sh_h))],
                [int(round(right - 1)), int(round(y_bot - sh_h * 1.9))],
            ], dtype=np.int32)
            cv2.fillConvexPoly(canvas, pts, 255)


def make_clean_stem_mask(
    shaft: np.ndarray,
    stem_w: float,
    thin_w: float,
    target_h: int,
    top_left_serif: float = 0.36,
    top_right_serif: float = 0.36,
    bot_left_serif: float = 0.38,
    bot_right_serif: float = 0.38,
) -> Tuple[np.ndarray, float]:
    """Создаёт изолированную маску вертикального ствола и возвращает (mask, center_x)."""
    pad_l = int(round(stem_w * max(top_left_serif, bot_left_serif))) + 4
    pad_r = int(round(stem_w * max(top_right_serif, bot_right_serif))) + 4
    w = pad_l + int(round(stem_w)) + pad_r
    h = max(8, int(round(target_h)))
    tmp = np.zeros((h, w), dtype=np.uint8)
    stem_cx = pad_l + stem_w / 2.0
    _draw_textured_stem(
        tmp, shaft, stem_cx, 0, h, stem_w, thin_w,
        top_left_serif=top_left_serif,
        top_right_serif=top_right_serif,
        bot_left_serif=bot_left_serif,
        bot_right_serif=bot_right_serif,
    )
    ys, xs = np.where(tmp > 0)
    if len(xs) == 0:
        return tmp, stem_cx
    x_min = int(xs.min())
    return trim_mask(tmp), stem_cx - x_min


def extract_crossbar(mask_h: np.ndarray, top_y: int, bot_y: int, stem_w: float) -> np.ndarray:
    """Вырезает горизонтальную перекладину из H/Н (строго между боковыми стойками)."""
    crop = extract_crop(mask_h, top_y, bot_y)
    ch, cw = crop.shape
    band_y1 = int(ch * 0.34)
    band_y2 = int(ch * 0.68)
    inner_x1 = min(cw // 3, max(1, int(stem_w * 0.9)))
    inner_x2 = max(inner_x1 + 1, cw - inner_x1)
    mid = crop[band_y1:band_y2, inner_x1:inner_x2]
    trimmed = trim_mask(mid)
    if trimmed.size == 0 or trimmed.shape[0] < 3:
        bar_h = max(4, int(round(stem_w * 0.45)))
        bar_w = max(8, int(round(cw * 0.55)))
        return np.full((bar_h, bar_w), 255, dtype=np.uint8)
    return trimmed


def _scrub_k_left_serif_stub(arms: np.ndarray, top_frac: float = 0.36, bot_frac: float = 0.68) -> np.ndarray:
    """Удаляет остаточный кусочек внутренней засечки ствола K на левом краю ветвей (сверху и снизу)."""
    out = arms.copy()
    ah, aw = out.shape
    if ah < 8 or aw < 8:
        return out
    # Верхняя зона: до тех пор, пока в столбце есть пиксели у левого края, отделённые белым просветом от верхней ветви
    top_end = max(2, int(round(ah * top_frac)))
    top_band = out[:top_end, :]
    col_any_top = np.any(top_band > 0, axis=0)
    if col_any_top[0]:
        gap_x = -1
        for x in range(1, min(aw, int(round(aw * 0.60)))):
            if not col_any_top[x]:
                gap_x = x
                break
        if gap_x > 0:
            out[:top_end, :gap_x] = 0
    # Нижняя зона: симметричная очистка возможного кусочка нижней засечки ствола
    bot_start = min(ah - 2, int(round(ah * bot_frac)))
    bot_band = out[bot_start:, :]
    col_any_bot = np.any(bot_band > 0, axis=0)
    if col_any_bot[0]:
        gap_x = -1
        for x in range(1, min(aw, int(round(aw * 0.60)))):
            if not col_any_bot[x]:
                gap_x = x
                break
        if gap_x > 0:
            out[bot_start:, :gap_x] = 0
    return trim_mask(out)


def extract_k_arms(k_src: np.ndarray, cap_top: int, baseline: int, stem_w: float) -> np.ndarray:
    """Чисто отделяет диагональные ветви K от её левого вертикального ствола без остатков засечек."""
    k_full = extract_crop(k_src, cap_top, baseline)
    ch, cw = k_full.shape
    # Проверяем плотность в верхней и нижней четверти (где диагонали уже отошли от ствола)
    top_band = k_full[int(ch * 0.14):int(ch * 0.30), :]
    bot_band = k_full[int(ch * 0.70):int(ch * 0.86), :]
    comb = np.vstack([top_band, bot_band]) if (top_band.size and bot_band.size) else k_full
    col_density = np.mean(comb > 0, axis=0)
    peak_idx = int(np.argmax(col_density[:max(1, int(cw * 0.38))]))
    cut_x = min(cw - 2, max(1, peak_idx + int(round(stem_w * 0.65))))
    for x in range(peak_idx + max(2, int(round(stem_w * 0.40))), min(cw - 1, int(cw * 0.55))):
        if col_density[x] < 0.35:
            cut_x = x
            break
    # НЕ сдвигаем cut_x влево, чтобы не захватить внутреннюю засечку вертикального ствола K
    arms = k_full[:, cut_x:].copy()
    return _scrub_k_left_serif_stub(trim_mask(arms))


def build_lowercase_e_glyph(
    bowl_o: np.ndarray,
    stem_w: float,
    thin_w: float,
    work_size: int,
    baseline: int,
) -> np.ndarray:
    """
    Собирает классическую округлую строчную e/е/ё из собственного овала O/О:
    гладкий внешний контур без прямоугольной правой стенки, тонкая перекладина
    и изящный открытый нижне-правый срез.
    """
    ch, cw = bowl_o.shape
    tmp = np.zeros((work_size, work_size), dtype=np.uint8)
    cx_t = work_size // 2
    x0 = cx_t - cw // 2
    y0 = baseline - ch
    place_on_canvas(tmp, bowl_o, x0, baseline)

    # Высота перекладины: чуть выше середины для классического аккуратного верхнего глазка
    bar_local_y = int(round(ch * 0.46))
    bar_h = max(4, int(round(thin_w * 0.94)))
    bar_y1 = bar_local_y - bar_h // 2
    bar_y2 = bar_y1 + bar_h

    # Строго соединяем левую и правую внутренние стенки овала O/О — выход за контур невозможен
    row_slice = bowl_o[max(0, bar_y1):min(ch, bar_y2 + 1), :]
    xs_row = np.where(np.any(row_slice > 0, axis=0))[0]
    if len(xs_row) >= 2:
        bar_x1 = int(xs_row[0]) + max(2, int(round(stem_w * 0.25)))
        bar_x2 = int(xs_row[-1]) - max(2, int(round(stem_w * 0.25)))
    else:
        bar_x1 = int(round(cw * 0.18))
        bar_x2 = int(round(cw * 0.82))
    _draw_serif_rect(tmp, x0 + bar_x1, x0 + bar_x2 + 1, y0 + bar_y1, y0 + bar_y2)

    # Чисто вырезаем нижне-правый открытый зев буквы 'e' с плавным диагональным срезом хвостика
    cut_pts = np.array([
        [int(round(x0 + cw * 0.50)), int(round(y0 + bar_y2))],
        [int(round(x0 + cw + 4)), int(round(y0 + bar_y2))],
        [int(round(x0 + cw + 4)), int(round(y0 + ch * 0.72))],
        [int(round(x0 + cw * 0.64)), int(round(y0 + ch * 0.77))],
    ], dtype=np.int32)
    cv2.fillConvexPoly(tmp, cut_pts, 0)
    return trim_mask(tmp)


def build_lowercase_f_glyph(
    shaft: np.ndarray,
    stem_w: float,
    thin_w: float,
    metrics: Dict[str, float],
    work_size: int,
) -> np.ndarray:
    """Классическая антиквенная строчная 'f' с плавной верхней дугой и аккуратной перекладиной."""
    baseline = int(metrics["baseline"])
    x_top = int(metrics["x_top"])
    asc_top = int(metrics["asc_top"])
    cap_h = int(metrics["cap_h"])
    cx = work_size // 2
    sw = max(6.0, stem_w * 0.88)
    tw = max(3.0, thin_w)
    canvas = np.zeros((work_size, work_size), dtype=np.uint8)

    stem_cx = cx - sw * 0.18
    stem_join_y = x_top + cap_h * 0.16
    _draw_textured_stem(
        canvas, shaft, stem_cx, stem_join_y, baseline, sw, tw,
        top_left_serif=0.0, top_right_serif=0.0,
        bot_left_serif=0.40, bot_right_serif=0.42,
    )
    # Плавная верхняя дуга вправо с точкой-каплей
    hook_x = stem_cx + sw * 2.05
    _stroke_broad_nib_bezier(
        canvas,
        (stem_cx, stem_join_y + sw * 0.20),
        (stem_cx, asc_top + cap_h * 0.01),
        (hook_x - sw * 0.35, asc_top - cap_h * 0.01),
        (hook_x, asc_top + cap_h * 0.11),
        rx=sw * 0.49,
        ry=tw * 0.49,
        taper_end=0.92,
    )
    cv2.circle(
        canvas,
        (int(round(hook_x - sw * 0.08)), int(round(asc_top + cap_h * 0.13))),
        max(3, int(round(sw * 0.40))),
        255,
        -1,
    )
    # Тонкая пропорциональная перекладина на уровне x_top
    bar_h = max(3.0, tw * 0.90)
    _draw_serif_rect(canvas, stem_cx - sw * 1.12, stem_cx + sw * 1.28, x_top, x_top + bar_h)
    return canvas


def build_lowercase_t_glyph(
    shaft: np.ndarray,
    stem_w: float,
    thin_w: float,
    metrics: Dict[str, float],
    work_size: int,
) -> np.ndarray:
    """Классическая антиквенная строчная 't' с невысоким верхним выступом и нижним закруглением вправо."""
    baseline = int(metrics["baseline"])
    x_top = int(metrics["x_top"])
    asc_top = int(metrics["asc_top"])
    cap_h = int(metrics["cap_h"])
    x_height = int(metrics["x_height"])
    cx = work_size // 2
    sw = max(6.0, stem_w * 0.88)
    tw = max(3.0, thin_w)
    canvas = np.zeros((work_size, work_size), dtype=np.uint8)

    t_top = max(asc_top, x_top - int(round(cap_h * 0.19)))
    stem_cx = cx - sw * 0.18
    curve_start_y = baseline - x_height * 0.24
    _draw_textured_stem(
        canvas, shaft, stem_cx, t_top, curve_start_y + tw * 0.4, sw, tw,
        top_left_serif=0.0, top_right_serif=0.0,
        bot_left_serif=0.0, bot_right_serif=0.0,
    )
    # Лёгкий скос на верхушке 't' (классический антиквенный штрих)
    sl_pts = np.array([
        [int(round(stem_cx - sw * 0.55)), int(round(t_top - 2))],
        [int(round(stem_cx + sw * 0.52)), int(round(t_top - 2))],
        [int(round(stem_cx - sw * 0.55)), int(round(t_top + cap_h * 0.08))],
    ], dtype=np.int32)
    cv2.fillConvexPoly(canvas, sl_pts, 0)

    # Плавный нижний хвостик вправо и чуть вверх
    _stroke_broad_nib_bezier(
        canvas,
        (stem_cx, curve_start_y),
        (stem_cx, baseline - tw * 0.12),
        (stem_cx + sw * 0.95, baseline + tw * 0.08),
        (stem_cx + sw * 1.62, baseline - x_height * 0.17),
        rx=sw * 0.49,
        ry=tw * 0.49,
        taper_end=0.72,
    )
    # Перекладина по линии x_top
    bar_h = max(3.0, tw * 0.90)
    _draw_serif_rect(canvas, stem_cx - sw * 1.04, stem_cx + sw * 1.42, x_top, x_top + bar_h)
    return canvas


def build_lowercase_g_glyph(
    bowl_o: np.ndarray,
    shaft: np.ndarray,
    stem_w: float,
    thin_w: float,
    metrics: Dict[str, float],
    work_size: int,
) -> np.ndarray:
    """Гармоничная одночастная строчная 'g' с чистым овалом и плавным нижним крючком влево."""
    baseline = int(metrics["baseline"])
    x_top = int(metrics["x_top"])
    desc_bot = int(metrics["desc_bot"])
    cx = work_size // 2
    sw = max(6.0, stem_w * 0.88)
    tw = max(3.0, thin_w)
    canvas = np.zeros((work_size, work_size), dtype=np.uint8)

    bw = bowl_o.shape[1]
    bx1 = cx - int(round(bw * 0.52))
    place_on_canvas(canvas, bowl_o, bx1, baseline)
    stem_cx = bx1 + bw - sw * 0.30
    desc_h = max(16.0, float(desc_bot - baseline))
    _draw_textured_stem(
        canvas, shaft, stem_cx, x_top, baseline + desc_h * 0.16, sw, tw,
        top_left_serif=0.0, top_right_serif=0.22,
        bot_left_serif=0.0, bot_right_serif=0.0,
    )
    # Нижний выносной крючок влево с каплей
    tip_x = bx1 + bw * 0.12
    tip_y = desc_bot - desc_h * 0.22
    _stroke_broad_nib_bezier(
        canvas,
        (stem_cx, baseline + desc_h * 0.08),
        (stem_cx, desc_bot - tw * 0.08),
        (bx1 + bw * 0.34, desc_bot + tw * 0.06),
        (tip_x, tip_y),
        rx=sw * 0.49,
        ry=tw * 0.49,
        taper_end=0.88,
    )
    cv2.circle(canvas, (int(round(tip_x + sw * 0.06)), int(round(tip_y - sw * 0.06))), max(3, int(round(sw * 0.40))), 255, -1)
    return canvas


def build_lowercase_m_glyph(
    shaft: np.ndarray,
    stem_w: float,
    thin_w: float,
    metrics: Dict[str, float],
    work_size: int,
) -> np.ndarray:
    """Классическая строчная 'm' с тремя ровными стволами и двумя одинаковыми плавными дугами."""
    baseline = int(metrics["baseline"])
    x_top = int(metrics["x_top"])
    x_height = int(metrics["x_height"])
    cx = work_size // 2
    sw_m = max(5.0, stem_w * 0.78)
    tw = max(3.0, thin_w)
    w_factor = float(metrics.get("w_scale", 0.74)) / 0.74
    gap_m = max(sw_m * 0.96, x_height * 0.21) * max(0.80, min(1.30, w_factor))
    w_tot = 3.0 * sw_m + 2.0 * gap_m
    max_w = work_size * 0.78
    if w_tot > max_w:
        sc = max_w / w_tot
        sw_m *= sc
        gap_m *= sc
        w_tot = max_w

    x0 = cx - w_tot / 2.0
    c1 = x0 + sw_m / 2.0
    c2 = c1 + sw_m + gap_m
    c3 = c2 + sw_m + gap_m
    canvas = np.zeros((work_size, work_size), dtype=np.uint8)

    _draw_textured_stem(
        canvas, shaft, c1, x_top, baseline, sw_m, tw,
        top_left_serif=0.38, top_right_serif=0.0,
        bot_left_serif=0.34, bot_right_serif=0.30,
    )
    _draw_textured_stem(
        canvas, shaft, c2, x_top + x_height * 0.26, baseline, sw_m, tw,
        top_left_serif=0.0, top_right_serif=0.0,
        bot_left_serif=0.28, bot_right_serif=0.28,
    )
    _draw_textured_stem(
        canvas, shaft, c3, x_top + x_height * 0.26, baseline, sw_m, tw,
        top_left_serif=0.0, top_right_serif=0.0,
        bot_left_serif=0.28, bot_right_serif=0.34,
    )
    pk = x_top + tw * 0.44
    for s_l, s_r in ((c1, c2), (c2, c3)):
        _stroke_broad_nib_bezier(
            canvas,
            (s_l, x_top + x_height * 0.36),
            (s_l + sw_m * 0.18, pk - tw * 0.12),
            (s_r - sw_m * 0.04, pk - tw * 0.12),
            (s_r, x_top + x_height * 0.36),
            rx=sw_m * 0.48,
            ry=tw * 0.45,
        )
    return canvas


def build_lowercase_y_glyph(
    shaft: np.ndarray,
    stem_w: float,
    thin_w: float,
    metrics: Dict[str, float],
    work_size: int,
) -> np.ndarray:
    """Гармоничная строчная 'y' в единой пластике с 'g' и 'j': плавная чаша и нижний крючок с каплей."""
    baseline = int(metrics["baseline"])
    x_top = int(metrics["x_top"])
    x_height = int(metrics["x_height"])
    desc_bot = int(metrics["desc_bot"])
    cx = work_size // 2
    sw = max(6.0, stem_w * 0.88)
    tw = max(3.0, thin_w)
    desc_h = max(16.0, float(desc_bot - baseline))
    canvas = np.zeros((work_size, work_size), dtype=np.uint8)

    w_factor = float(metrics.get("w_scale", 0.74)) / 0.74
    cup_w = x_height * 0.72 * max(0.82, min(1.25, w_factor))
    lx = cx - cup_w * 0.50
    rx = cx + cup_w * 0.50

    # Левая плавно спускающаяся дуга, естественно читаемая как 'y' и перетекающая в правый ствол
    _stroke_broad_nib_bezier(
        canvas,
        (lx, x_top + tw * 0.45),
        (lx + cup_w * 0.18, baseline - x_height * 0.14),
        (cx + cup_w * 0.08, baseline + tw * 0.04),
        (rx - sw * 0.12, baseline - x_height * 0.22),
        rx=sw * 0.44,
        ry=tw * 0.46,
    )
    sh_h = max(3.0, tw * 0.90)
    _draw_serif_rect(canvas, lx - sw * 0.80, lx + sw * 0.66, x_top, x_top + sh_h)

    # Правый ровный вертикальный ствол с засечкой и нижним крючком (как у 'g')
    _draw_textured_stem(
        canvas, shaft, rx, x_top, baseline + desc_h * 0.16, sw, tw,
        top_left_serif=0.20, top_right_serif=0.36,
        bot_left_serif=0.0, bot_right_serif=0.0,
    )
    tip_x = lx + cup_w * 0.06
    tip_y = desc_bot - desc_h * 0.22
    _stroke_broad_nib_bezier(
        canvas,
        (rx, baseline + desc_h * 0.08),
        (rx, desc_bot - tw * 0.08),
        (lx + cup_w * 0.30, desc_bot + tw * 0.06),
        (tip_x, tip_y),
        rx=sw * 0.49,
        ry=tw * 0.49,
        taper_end=0.88,
    )
    cv2.circle(canvas, (int(round(tip_x + sw * 0.06)), int(round(tip_y - sw * 0.06))), max(3, int(round(sw * 0.40))), 255, -1)
    return canvas


def _place_arch_with_clean_left_stem(
    canvas: np.ndarray,
    arch_u: np.ndarray,
    shaft: np.ndarray,
    stem_w: float,
    thin_w: float,
    stem_top_y: float,
    baseline: int,
    cx: int,
    top_left_serif: float,
    top_right_serif: float,
    bot_left_serif: float,
    bot_right_serif: float,
) -> None:
    """Выравнивает вертикальный ствол строго по левой ножке arch_u и срезает любой выступ арки слева от ствола."""
    ah, aw = arch_u.shape
    arch_x0 = cx - aw // 2
    sw = max(6.0, stem_w * 0.88)

    # Находим центр левой ножки арки в нижней части (55%..82%)
    leg_band = arch_u[int(ah * 0.55):int(ah * 0.82), :max(1, aw // 2)]
    col_d = np.mean(leg_band > 0, axis=0) if leg_band.size else np.array([1.0])
    peak = int(np.argmax(col_d))
    thr = max(0.50, float(col_d[peak]) * 0.72)
    lx1 = peak
    while lx1 > 0 and col_d[lx1 - 1] >= thr:
        lx1 -= 1
    lx2 = peak + 1
    while lx2 < len(col_d) and col_d[lx2] >= thr:
        lx2 += 1
    stem_cx = arch_x0 + (lx1 + lx2) / 2.0
    stem_left_edge = stem_cx - sw / 2.0

    # Срезаем всё у arch_u левее внешней левой кромки ствола, чтобы сбоку не торчал бугорок!
    arch_clipped = arch_u.copy()
    clip_cols = max(0, min(aw, int(round(stem_left_edge - arch_x0 + 2))))
    if clip_cols > 0:
        arch_clipped[:, :clip_cols] = 0
    place_on_canvas(canvas, arch_clipped, arch_x0, baseline)

    _draw_textured_stem(
        canvas, shaft, stem_cx, stem_top_y, baseline, sw, thin_w,
        top_left_serif=top_left_serif, top_right_serif=top_right_serif,
        bot_left_serif=bot_left_serif, bot_right_serif=bot_right_serif,
    )


def build_lowercase_j_glyph(
    shaft: np.ndarray,
    dot: np.ndarray,
    stem_w: float,
    thin_w: float,
    metrics: Dict[str, float],
    work_size: int,
) -> np.ndarray:
    """Классическая строчная 'j' с ровным стволом, плавным крючком влево и точкой строго по оси ствола."""
    baseline = int(metrics["baseline"])
    x_top = int(metrics["x_top"])
    desc_bot = int(metrics["desc_bot"])
    cx = work_size // 2
    sw = max(6.0, stem_w * 0.88)
    tw = max(3.0, thin_w)
    canvas = np.zeros((work_size, work_size), dtype=np.uint8)

    stem_cx = cx + sw * 0.28
    desc_h = max(16.0, float(desc_bot - baseline))
    _draw_textured_stem(
        canvas, shaft, stem_cx, x_top, baseline + desc_h * 0.16, sw, tw,
        top_left_serif=0.44, top_right_serif=0.06,
        bot_left_serif=0.0, bot_right_serif=0.0,
    )
    tip_x = stem_cx - sw * 1.62
    tip_y = desc_bot - desc_h * 0.22
    _stroke_broad_nib_bezier(
        canvas,
        (stem_cx, baseline + desc_h * 0.08),
        (stem_cx, desc_bot - tw * 0.08),
        (stem_cx - sw * 1.05, desc_bot + tw * 0.06),
        (tip_x, tip_y),
        rx=sw * 0.49,
        ry=tw * 0.49,
        taper_end=0.88,
    )
    cv2.circle(canvas, (int(round(tip_x + sw * 0.06)), int(round(tip_y - sw * 0.06))), max(3, int(round(sw * 0.40))), 255, -1)
    dot_y = x_top - max(5, int(round(stem_w * 0.48)))
    place_on_canvas(canvas, dot, stem_cx - dot.shape[1] / 2.0, dot_y)
    return canvas


def build_lowercase_r_glyph(
    shaft: np.ndarray,
    stem_w: float,
    thin_w: float,
    metrics: Dict[str, float],
    work_size: int,
) -> np.ndarray:
    """Классическая строчная 'r' с вертикальным стволом и коротким плавным плечом с каплей."""
    baseline = int(metrics["baseline"])
    x_top = int(metrics["x_top"])
    x_height = int(metrics["x_height"])
    cx = work_size // 2
    sw = max(6.0, stem_w * 0.88)
    tw = max(3.0, thin_w)
    canvas = np.zeros((work_size, work_size), dtype=np.uint8)

    stem_cx = cx - sw * 0.56
    _draw_textured_stem(
        canvas, shaft, stem_cx, x_top, baseline, sw, tw,
        top_left_serif=0.42, top_right_serif=0.0,
        bot_left_serif=0.40, bot_right_serif=0.42,
    )
    # Изящное правое плечо 'r' от ствола вверх и слегка вниз к капле
    tip_x = stem_cx + x_height * 0.50
    tip_y = x_top + x_height * 0.21
    _stroke_broad_nib_bezier(
        canvas,
        (stem_cx + sw * 0.05, x_top + x_height * 0.28),
        (stem_cx + sw * 0.45, x_top + tw * 0.05),
        (tip_x - sw * 0.20, x_top + tw * 0.08),
        (tip_x, tip_y),
        rx=sw * 0.44,
        ry=tw * 0.46,
        taper_end=0.88,
    )
    cv2.circle(canvas, (int(round(tip_x - sw * 0.06)), int(round(tip_y + sw * 0.02))), max(3, int(round(sw * 0.39))), 255, -1)
    return canvas


def build_cyrillic_b_glyph(
    bowl_o: np.ndarray,
    shaft: np.ndarray,
    stem_w: float,
    thin_w: float,
    metrics: Dict[str, float],
    work_size: int,
) -> np.ndarray:
    """Плавная классическая строчная 'б' без резкого уступа на стыке стойки и верхнего хвостика."""
    baseline = int(metrics["baseline"])
    x_top = int(metrics["x_top"])
    asc_top = int(metrics["asc_top"])
    cap_h = int(metrics["cap_h"])
    x_height = int(metrics["x_height"])
    cx = work_size // 2
    sw = max(6.0, stem_w * 0.88)
    tw = max(3.0, thin_w)
    canvas = np.zeros((work_size, work_size), dtype=np.uint8)

    bw = bowl_o.shape[1]
    x0 = cx - bw // 2
    place_on_canvas(canvas, bowl_o, x0, baseline)

    left_cx = x0 + sw * 0.44
    # Плавная левая восходящая стойка, загибающаяся вправо в верхнее крыло 'б'
    _stroke_broad_nib_bezier(
        canvas,
        (left_cx, baseline - x_height * 0.42),
        (left_cx - sw * 0.06, x_top - cap_h * 0.14),
        (left_cx + sw * 0.28, asc_top + cap_h * 0.08),
        (x0 + bw * 0.86, asc_top + cap_h * 0.08),
        rx=sw * 0.48,
        ry=tw * 0.48,
        taper_end=0.96,
    )
    # Небольшой мягкий антиквенный взлёт на правом кончике крыла 'б'
    _stroke_broad_nib_bezier(
        canvas,
        (x0 + bw * 0.72, asc_top + cap_h * 0.08),
        (x0 + bw * 0.88, asc_top + cap_h * 0.08),
        (x0 + bw * 0.96, asc_top + cap_h * 0.05),
        (x0 + bw * 0.99, asc_top + cap_h * 0.00),
        rx=sw * 0.36,
        ry=tw * 0.45,
        taper_end=0.90,
        steps=48,
    )
    return canvas


def build_cyrillic_f_glyph(
    f_cap_scaled: Optional[np.ndarray],
    bowl_o: np.ndarray,
    shaft: np.ndarray,
    stem_w: float,
    thin_w: float,
    metrics: Dict[str, float],
    work_size: int,
) -> np.ndarray:
    """Строчная 'ф' с ровным центральным стволом без утолщений и ступенек."""
    baseline = int(metrics["baseline"])
    x_top = int(metrics["x_top"])
    asc_top = int(metrics["asc_top"])
    desc_bot = int(metrics["desc_bot"])
    cap_h = int(metrics["cap_h"])
    cx = work_size // 2
    tw = max(3.0, thin_w)
    canvas = np.zeros((work_size, work_size), dtype=np.uint8)

    ext_top = max(asc_top, x_top - int(round(cap_h * 0.16)))
    if f_cap_scaled is not None:
        fh, fw = f_cap_scaled.shape
        x0 = cx - fw // 2
        place_on_canvas(canvas, f_cap_scaled, x0, baseline)
        # Измеряем точную ось и толщину центрального ствола самой буквы Ф
        mid_x1 = int(fw * 0.34)
        mid_x2 = max(mid_x1 + 1, int(fw * 0.66))
        band = f_cap_scaled[int(fh * 0.25):int(fh * 0.75), mid_x1:mid_x2]
        col_d = np.mean(band > 0, axis=0) if band.size else np.array([1.0])
        peak_rel = int(np.argmax(col_d))
        thr = max(0.55, float(col_d[peak_rel]) * 0.75)
        sx1 = peak_rel
        while sx1 > 0 and col_d[sx1 - 1] >= thr:
            sx1 -= 1
        sx2 = peak_rel + 1
        while sx2 < len(col_d) and col_d[sx2] >= thr:
            sx2 += 1
        f_sw = float(max(stem_w * 0.70, min(stem_w * 1.02, sx2 - sx1)))
        stem_cx = x0 + mid_x1 + (sx1 + sx2) / 2.0
    else:
        f_bowl = resize_and_compensate(bowl_o, int(round(bowl_o.shape[1] * 1.18)), int(metrics["x_height"]), stem_w, 0.91)
        place_on_canvas(canvas, f_bowl, cx - f_bowl.shape[1] // 2, baseline)
        f_sw = stem_w * 0.88
        stem_cx = float(cx)

    # Продлеваем центральный ствол вверх и вниз с тем же размером и аккуратными засечками
    _draw_textured_stem(
        canvas, shaft, stem_cx, ext_top, x_top + int(round(cap_h * 0.14)), f_sw, tw,
        top_left_serif=0.38, top_right_serif=0.38,
        bot_left_serif=0.0, bot_right_serif=0.0,
    )
    _draw_textured_stem(
        canvas, shaft, stem_cx, baseline - int(round(cap_h * 0.14)), desc_bot, f_sw, tw,
        top_left_serif=0.0, top_right_serif=0.0,
        bot_left_serif=0.38, bot_right_serif=0.38,
    )
    return canvas


def extract_diacritic_above(mask: np.ndarray, cap_top: int, min_gap: int = 2) -> Optional[np.ndarray]:
    """Вырезает диакритику строго выше линии cap_top (точки у Ё, краткая у Й)."""
    top_zone = mask[:max(1, cap_top - min_gap), :]
    if not np.any(top_zone > 0):
        return None
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(top_zone, connectivity=8)
    clean = np.zeros_like(top_zone)
    kept = 0
    for i in range(1, n_lbl):
        _, _, _, _, area = stats[i]
        if area >= 20:
            clean[labels == i] = 255
            kept += 1
    if kept == 0:
        return None
    return trim_mask(clean)


def make_ellipse_dot(diameter: float) -> np.ndarray:
    d = max(6, int(round(diameter)))
    img = np.zeros((d, d), dtype=np.uint8)
    rx = max(2, d // 2 - 1)
    ry = max(2, d // 2 - 1)
    cv2.ellipse(img, (d // 2, d // 2), (rx, ry), 0, 0, 360, 255, -1)
    return img


def make_descender_body_crop(mask: np.ndarray, cap_top: int, baseline: int) -> Tuple[np.ndarray, int]:
    """
    Для букв с хвостиком ниже базовой линии (Ц, Щ, Д):
    возвращает (полный кроп глифа, смещение нижней части ниже baseline в исходных px).
    """
    _, _, _, y2 = get_bbox(mask)
    crop = extract_crop(mask, cap_top, baseline, clip_top=True, clip_bot=False)
    tail_drop = max(0, y2 - baseline)
    return crop, tail_drop


def finalize_glyph(canvas: np.ndarray, work_size: int, out_size: int, blur_radius: int, smooth: bool) -> np.ndarray:
    fused = fuse_ink(canvas, blur_radius=blur_radius)
    out_inv = 255 - fused
    if out_size != work_size:
        out_inv = cv2.resize(out_inv, (out_size, out_size), interpolation=cv2.INTER_AREA)
    if not smooth:
        _, out_inv = cv2.threshold(out_inv, 140, 255, cv2.THRESH_BINARY)
    return out_inv


def load_caps(png_dir: str, work_size: int) -> Tuple[Dict[str, np.ndarray], Tuple[int, int]]:
    caps: Dict[str, np.ndarray] = {}
    orig_size = (128, 128)
    found_any = False
    for ch in LATIN_UPPER + CYR_UPPER:
        p = find_glyph_png(png_dir, ch)
        if not p:
            continue
        m, sz = load_glyph_mask(p, target_size=work_size)
        if m is not None:
            caps[ch] = m
            if not found_any and sz[0] > 0:
                orig_size = sz
                found_any = True
    return caps, orig_size


def measure_metrics(caps: Dict[str, np.ndarray], work_size: int, x_ratio: float) -> Dict[str, float]:
    # Используем медиану по нескольким базовым прописным без диакритики и хвостов
    metric_refs = [c for c in ("Н", "H", "О", "O", "П", "Е", "E", "М", "M", "В", "B") if c in caps]
    if not metric_refs:
        metric_refs = [c for c in caps if c not in ("Ё", "Й", "Д", "Ц", "Щ")][:6] or list(caps.keys())

    tops, bots = [], []
    for c in metric_refs:
        _, y1, _, y2 = get_bbox(caps[c])
        tops.append(y1)
        bots.append(y2)

    cap_top = int(round(float(np.median(tops))))
    baseline = int(round(float(np.median(bots))))
    cap_h = max(32, baseline - cap_top)

    # Измеряем толщину штриха: приоритет I -> левая стойка Н/H -> П -> Е/E
    if "I" in caps:
        stem_w = measure_stem_width_from_glyph(caps["I"], cap_top, baseline, left_half_only=False)
    elif "Н" in caps:
        stem_w = measure_stem_width_from_glyph(caps["Н"], cap_top, baseline, left_half_only=True)
    elif "H" in caps:
        stem_w = measure_stem_width_from_glyph(caps["H"], cap_top, baseline, left_half_only=True)
    elif "П" in caps:
        stem_w = measure_stem_width_from_glyph(caps["П"], cap_top, baseline, left_half_only=True)
    else:
        any_ref = caps[metric_refs[0]]
        stem_w = measure_stem_width_from_glyph(any_ref, cap_top, baseline, left_half_only=True)

    # Ограничиваем аномальные значения толщины
    stem_w = float(max(cap_h * 0.06, min(cap_h * 0.28, stem_w)))
    thin_w = measure_thin_stroke_height(caps, cap_top, baseline, stem_w)

    x_height = int(round(cap_h * x_ratio))
    x_top = baseline - x_height
    asc_top = max(8, int(round(cap_top - cap_h * 0.04)))
    desc_bot = min(work_size - 8, int(round(baseline + cap_h * 0.28)))

    return {
        "cap_top": cap_top,
        "baseline": baseline,
        "cap_h": cap_h,
        "x_height": x_height,
        "x_top": x_top,
        "asc_top": asc_top,
        "desc_bot": desc_bot,
        "stem_w": stem_w,
        "thin_w": thin_w,
    }


def detect_target_scripts(requested: str, caps: Dict[str, np.ndarray]) -> List[str]:
    if requested == "none":
        return []
    has_lat = sum(1 for c in LATIN_UPPER if c in caps)
    has_cyr = sum(1 for c in CYR_UPPER if c in caps)
    if requested == "latin":
        return ["latin"]
    if requested == "cyrillic":
        return ["cyrillic"]
    if requested == "both":
        out = []
        if has_lat >= 2:
            out.append("latin")
        if has_cyr >= 2:
            out.append("cyrillic")
        return out or ["cyrillic" if has_cyr >= has_lat else "latin"]
    # auto
    if has_lat >= 10 and has_cyr >= 10:
        return ["latin", "cyrillic"]
    if has_cyr >= has_lat and has_cyr >= 2:
        return ["cyrillic"]
    return ["latin"]


def _get_cap(caps: Dict[str, np.ndarray], ch: str) -> Optional[np.ndarray]:
    if ch in caps:
        return caps[ch]
    alt = HOMOGLYPH_MAP.get(ch)
    if alt and alt in caps:
        return caps[alt]
    return None


def _build_primitives(caps: Dict[str, np.ndarray], metrics: Dict[str, float]) -> Dict[str, np.ndarray]:
    cap_top = int(metrics["cap_top"])
    baseline = int(metrics["baseline"])
    cap_h = int(metrics["cap_h"])
    x_height = int(metrics["x_height"])
    asc_top = int(metrics["asc_top"])
    desc_bot = int(metrics["desc_bot"])
    stem_w = float(metrics["stem_w"])
    thin_w = float(metrics["thin_w"])
    w_scale = float(metrics.get("w_scale", 0.74))

    def scale_cap(ch: str, w_scale: float, h_target: int, stem_ratio: float = 0.92) -> Optional[np.ndarray]:
        m = _get_cap(caps, ch)
        if m is None:
            return None
        src = extract_crop(m, cap_top, baseline)
        tw = max(1, int(round(src.shape[1] * w_scale)))
        return resize_and_compensate(src, tw, h_target, stem_w, stem_ratio)

    # Вертикальная стойка (I -> левая стойка H/Н -> левая стойка П -> левая стойка Е/E)
    if "I" in caps:
        raw_stem = extract_crop(caps["I"], cap_top, baseline)
    elif _get_cap(caps, "H") is not None:
        raw_stem = extract_left_stem(_get_cap(caps, "H"), cap_top, baseline, stem_w)
    elif "П" in caps:
        raw_stem = extract_left_stem(caps["П"], cap_top, baseline, stem_w)
    elif _get_cap(caps, "E") is not None:
        raw_stem = extract_left_stem(_get_cap(caps, "E"), cap_top, baseline, stem_w)
    else:
        any_m = next(iter(caps.values()))
        raw_stem = extract_left_stem(any_m, cap_top, baseline, stem_w)

    # Чистый вертикальный ствол (текстура шрифта без растянутых перемычек и гигантских засечек)
    shaft = extract_stem_shaft(raw_stem, stem_w)
    clean_sw = max(6.0, stem_w * 0.88)
    stem_short, stem_short_cx = make_clean_stem_mask(
        shaft, clean_sw, thin_w, x_height,
        top_left_serif=0.34, top_right_serif=0.22,
        bot_left_serif=0.34, bot_right_serif=0.36,
    )
    stem_tall, stem_tall_cx = make_clean_stem_mask(
        shaft, clean_sw, thin_w, baseline - asc_top,
        top_left_serif=0.40, top_right_serif=0.14,
        bot_left_serif=0.36, bot_right_serif=0.36,
    )
    stem_desc, stem_desc_cx = make_clean_stem_mask(
        shaft, clean_sw, thin_w, desc_bot - int(metrics["x_top"]),
        top_left_serif=0.34, top_right_serif=0.10,
        bot_left_serif=0.38, bot_right_serif=0.38,
    )
    stem_desc_tall, _ = make_clean_stem_mask(
        shaft, clean_sw, thin_w, desc_bot - max(8, int(metrics["x_top"] - cap_h * 0.14)),
        top_left_serif=0.36, top_right_serif=0.36,
        bot_left_serif=0.36, bot_right_serif=0.36,
    )

    # Овал (O / О) — пропорционально базовой книжной ширине строчных w_scale
    bowl_o = scale_cap("O", w_scale, x_height, 0.92)
    if bowl_o is None:
        bw = max(12, int(round(x_height * (w_scale / 0.86) * 0.88)))
        bowl_o = np.zeros((x_height, bw), dtype=np.uint8)
        cv2.ellipse(bowl_o, (bw // 2, x_height // 2), (bw // 2 - int(stem_w * 0.5), x_height // 2 - int(stem_w * 0.45)), 0, 0, 360, 255, int(round(stem_w * 0.85)))

    # Перекладина (из H / Н)
    h_src = _get_cap(caps, "H")
    if h_src is not None:
        raw_bar = extract_crossbar(h_src, cap_top, baseline, stem_w)
    else:
        raw_bar = np.full((max(4, int(round(thin_w))), max(10, int(round(bowl_o.shape[1] * 0.72)))), 255, dtype=np.uint8)
    crossbar = resize_and_compensate(raw_bar, max(4, int(round(bowl_o.shape[1] * 0.70))), max(4, int(round(thin_w * 0.95))), stem_w, 0.88)

    # Арка (из перевёрнутой U; если U нет — верхняя дуга О + стойки)
    u_scaled = scale_cap("U", w_scale, x_height, 0.92)
    if u_scaled is not None:
        arch_u = cv2.rotate(u_scaled, cv2.ROTATE_180)
    else:
        arch_w = max(12, int(round(bowl_o.shape[1] * 0.95)))
        arch_u = np.zeros((x_height, arch_w), dtype=np.uint8)
        top_arc = bowl_o[:max(4, int(bowl_o.shape[0] * 0.48)), :]
        top_arc_r = resize_and_compensate(top_arc, arch_w, top_arc.shape[0], stem_w, 0.92)
        place_on_canvas(arch_u, top_arc_r, 0, 0, align_bottom=False)
        place_on_canvas(arch_u, stem_short, 0, x_height)
        place_on_canvas(arch_u, stem_short, arch_w - stem_short.shape[1], x_height)
        arch_u = trim_mask(arch_u)

    # Крючок (запасной примитив)
    hk_h = x_height + int(cap_h * 0.25)
    hk_w = max(stem_tall.shape[1] + int(stem_w * 1.4), int(round(bowl_o.shape[1] * 0.55)))
    hook_j = np.zeros((hk_h, hk_w), dtype=np.uint8)
    place_on_canvas(hook_j, stem_tall, 0, hk_h)
    cap_arc = bowl_o[:max(4, int(bowl_o.shape[0] * 0.36)), :max(4, int(bowl_o.shape[1] * 0.60))]
    cap_arc_r = resize_and_compensate(cap_arc, hk_w, int(cap_arc.shape[0] * 0.95), stem_w, 0.90)
    place_on_canvas(hook_j, cap_arc_r, 0, 0, align_bottom=False)
    hook_j = trim_mask(hook_j)

    # Всегда чистая круглая точка (не вырезка кривого фрагмента из хвостика J!)
    dot = make_ellipse_dot(stem_w * 1.02)

    # Диакритика для Ё (две точки) и Й (краткая)
    diaeresis = extract_diacritic_above(caps["Ё"], cap_top) if "Ё" in caps else None
    if diaeresis is not None:
        diaeresis = resize_and_compensate(
            diaeresis,
            max(12, int(round(diaeresis.shape[1] * 0.86))),
            max(6, int(round(diaeresis.shape[0] * 0.86))),
            stem_w,
            0.94,
        )
    else:
        d_one = make_ellipse_dot(stem_w * 0.92)
        gap = max(4, int(round(stem_w * 0.95)))
        diaeresis = np.zeros((d_one.shape[0], d_one.shape[1] * 2 + gap), dtype=np.uint8)
        place_on_canvas(diaeresis, d_one, 0, d_one.shape[0])
        place_on_canvas(diaeresis, d_one, d_one.shape[1] + gap, d_one.shape[0])

    breve = extract_diacritic_above(caps["Й"], cap_top) if "Й" in caps else None
    if breve is not None:
        breve = resize_and_compensate(
            breve,
            max(12, int(round(breve.shape[1] * 0.88))),
            max(6, int(round(breve.shape[0] * 0.88))),
            stem_w,
            0.94,
        )
    else:
        bot_arc = bowl_o[int(bowl_o.shape[0] * 0.62):, :]
        breve = resize_and_compensate(bot_arc, max(14, int(round(bowl_o.shape[1] * 0.56))), max(8, int(round(stem_w * 0.90))), stem_w, 0.92)

    return {
        "shaft": shaft,
        "stem_short": stem_short,
        "stem_short_cx": stem_short_cx,
        "stem_tall": stem_tall,
        "stem_tall_cx": stem_tall_cx,
        "stem_desc": stem_desc,
        "stem_desc_cx": stem_desc_cx,
        "stem_desc_tall": stem_desc_tall,
        "bowl_o": bowl_o,
        "crossbar": crossbar,
        "arch_u": arch_u,
        "hook_j": hook_j,
        "dot": dot,
        "diaeresis": diaeresis,
        "breve": breve,
    }


def generate_latin_lowercase(
    caps: Dict[str, np.ndarray],
    prims: Dict[str, np.ndarray],
    metrics: Dict[str, float],
    work_size: int,
    out_size: int,
    blur_radius: int,
    smooth: bool,
) -> Dict[str, np.ndarray]:
    cap_top = int(metrics["cap_top"])
    baseline = int(metrics["baseline"])
    cap_h = int(metrics["cap_h"])
    x_height = int(metrics["x_height"])
    x_top = int(metrics["x_top"])
    desc_bot = int(metrics["desc_bot"])
    stem_w = float(metrics["stem_w"])
    thin_w = float(metrics["thin_w"])

    shaft = prims["shaft"]
    stem_short = prims["stem_short"]
    stem_short_cx = float(prims["stem_short_cx"])
    stem_tall = prims["stem_tall"]
    stem_tall_cx = float(prims["stem_tall_cx"])
    stem_desc = prims["stem_desc"]
    stem_desc_cx = float(prims["stem_desc_cx"])
    bowl_o = prims["bowl_o"]
    arch_u = prims["arch_u"]
    dot = prims["dot"]

    def get_scaled(ch: str, w_scale: float, h_target: int, stem_ratio: float = 0.92) -> Optional[np.ndarray]:
        m = _get_cap(caps, ch)
        if m is None:
            return None
        src = extract_crop(m, cap_top, baseline)
        return resize_and_compensate(src, max(1, int(round(src.shape[1] * w_scale))), h_target, stem_w, stem_ratio)

    w_scale = float(metrics.get("w_scale", 0.74))
    out: Dict[str, np.ndarray] = {}
    cx = work_size // 2

    for ch in LATIN_LOWER:
        canvas = np.zeros((work_size, work_size), dtype=np.uint8)

        if ch in "cosvwxz":
            part = get_scaled(ch.upper(), w_scale, x_height, 0.92)
            if part is None:
                continue
            place_on_canvas(canvas, part, cx - part.shape[1] // 2, baseline)

        elif ch == "u":
            part = get_scaled("U", w_scale, x_height, 0.92)
            if part is None:
                part = cv2.rotate(arch_u, cv2.ROTATE_180)
            place_on_canvas(canvas, part, cx - part.shape[1] // 2, baseline)

        elif ch == "i":
            x_stem = cx - stem_short_cx
            place_on_canvas(canvas, stem_short, x_stem, baseline)
            place_on_canvas(canvas, dot, cx - dot.shape[1] / 2.0, x_top - max(5, int(round(stem_w * 0.48))))

        elif ch == "l":
            place_on_canvas(canvas, stem_tall, cx - stem_tall_cx, baseline)

        elif ch == "n":
            _place_arch_with_clean_left_stem(
                canvas, arch_u, shaft, stem_w, thin_w, x_top, baseline, cx,
                top_left_serif=0.36, top_right_serif=0.0,
                bot_left_serif=0.36, bot_right_serif=0.36,
            )

        elif ch == "h":
            _place_arch_with_clean_left_stem(
                canvas, arch_u, shaft, stem_w, thin_w, metrics["asc_top"], baseline, cx,
                top_left_serif=0.40, top_right_serif=0.14,
                bot_left_serif=0.36, bot_right_serif=0.36,
            )

        elif ch == "m":
            canvas = build_lowercase_m_glyph(shaft, stem_w, thin_w, metrics, work_size)

        elif ch == "r":
            canvas = build_lowercase_r_glyph(shaft, stem_w, thin_w, metrics, work_size)

        elif ch == "b":
            off = int(round(stem_w * 0.34))
            w_tot = bowl_o.shape[1] + off
            x0 = cx - w_tot // 2
            place_on_canvas(canvas, bowl_o, x0 + off, baseline)
            _draw_textured_stem(
                canvas, shaft, x0 + stem_w * 0.44, metrics["asc_top"], baseline,
                stem_w * 0.88, thin_w,
                top_left_serif=0.40, top_right_serif=0.14,
                bot_left_serif=0.38, bot_right_serif=0.0,
            )

        elif ch == "d":
            off = int(round(stem_w * 0.34))
            w_tot = bowl_o.shape[1] + off
            x0 = cx - w_tot // 2
            place_on_canvas(canvas, bowl_o, x0, baseline)
            _draw_textured_stem(
                canvas, shaft, x0 + w_tot - stem_w * 0.44, metrics["asc_top"], baseline,
                stem_w * 0.88, thin_w,
                top_left_serif=0.40, top_right_serif=0.10,
                bot_left_serif=0.0, bot_right_serif=0.38,
            )

        elif ch == "p":
            off = int(round(stem_w * 0.34))
            w_tot = bowl_o.shape[1] + off
            x0 = cx - w_tot // 2
            place_on_canvas(canvas, bowl_o, x0 + off, baseline)
            _draw_textured_stem(
                canvas, shaft, x0 + stem_w * 0.44, x_top, desc_bot,
                stem_w * 0.88, thin_w,
                top_left_serif=0.36, top_right_serif=0.0,
                bot_left_serif=0.38, bot_right_serif=0.38,
            )

        elif ch == "q":
            off = int(round(stem_w * 0.34))
            w_tot = bowl_o.shape[1] + off
            x0 = cx - w_tot // 2
            place_on_canvas(canvas, bowl_o, x0, baseline)
            _draw_textured_stem(
                canvas, shaft, x0 + w_tot - stem_w * 0.44, x_top, desc_bot,
                stem_w * 0.88, thin_w,
                top_left_serif=0.0, top_right_serif=0.34,
                bot_left_serif=0.38, bot_right_serif=0.38,
            )

        elif ch == "a":
            off = int(round(stem_w * 0.26))
            w_tot = bowl_o.shape[1] + off
            x0 = cx - w_tot // 2
            place_on_canvas(canvas, bowl_o, x0, baseline)
            _draw_textured_stem(
                canvas, shaft, x0 + w_tot - stem_w * 0.44, x_top, baseline,
                stem_w * 0.86, thin_w,
                top_left_serif=0.0, top_right_serif=0.12,
                bot_left_serif=0.0, bot_right_serif=0.36,
            )

        elif ch == "e":
            e_mask = build_lowercase_e_glyph(bowl_o, stem_w, thin_w, work_size, baseline)
            place_on_canvas(canvas, e_mask, cx - e_mask.shape[1] // 2, baseline)

        elif ch == "f":
            canvas = build_lowercase_f_glyph(shaft, stem_w, thin_w, metrics, work_size)

        elif ch == "t":
            canvas = build_lowercase_t_glyph(shaft, stem_w, thin_w, metrics, work_size)

        elif ch == "g":
            canvas = build_lowercase_g_glyph(bowl_o, shaft, stem_w, thin_w, metrics, work_size)

        elif ch == "j":
            canvas = build_lowercase_j_glyph(shaft, dot, stem_w, thin_w, metrics, work_size)

        elif ch == "k":
            k_src = _get_cap(caps, "K")
            if k_src is None:
                continue
            k_arms = extract_k_arms(k_src, cap_top, baseline, stem_w)
            k_arms_scaled = resize_and_compensate(k_arms, max(4, int(round(k_arms.shape[1] * w_scale))), x_height, stem_w, 0.90)
            overlap = int(round(stem_w * 0.14))
            # Дополнительная страховка: очищаем крайний верхне-левый угол ветвей (над диагональю),
            # чтобы на правом боку ствола гарантированно не торчала засечка от K
            ka_clean = k_arms_scaled.copy()
            ka_h = ka_clean.shape[0]
            ka_clean[:int(round(ka_h * 0.28)), :min(ka_clean.shape[1], max(1, overlap + 4))] = 0
            w_tot = int(round(stem_w * 0.88)) + ka_clean.shape[1] - overlap
            x0 = cx - w_tot // 2
            _draw_textured_stem(
                canvas, shaft, x0 + stem_w * 0.44, metrics["asc_top"], baseline,
                stem_w * 0.88, thin_w,
                top_left_serif=0.40, top_right_serif=0.14,
                bot_left_serif=0.38, bot_right_serif=0.34,
            )
            place_on_canvas(canvas, ka_clean, x0 + int(round(stem_w * 0.88)) - overlap, baseline)

        elif ch == "y":
            canvas = build_lowercase_y_glyph(shaft, stem_w, thin_w, metrics, work_size)

        out[ch] = finalize_glyph(canvas, work_size, out_size, blur_radius, smooth)

    return out


def generate_cyrillic_lowercase(
    caps: Dict[str, np.ndarray],
    prims: Dict[str, np.ndarray],
    metrics: Dict[str, float],
    work_size: int,
    out_size: int,
    blur_radius: int,
    smooth: bool,
    style: str = "classic",
) -> Dict[str, np.ndarray]:
    """
    Генерирует все 33 строчные кириллические буквы (а-я, ё) из заглавных А-Я, Ё:
      • classic:   настоящие строчные формы а, б, е, р, у, ф + выносные д, ц, щ + настоящая диакритика ё, й
      • smallcaps: оптически компенсированные малые прописные с сохранением выносных д, ц, щ, р, у, ф
    """
    cap_top = int(metrics["cap_top"])
    baseline = int(metrics["baseline"])
    cap_h = int(metrics["cap_h"])
    x_height = int(metrics["x_height"])
    x_top = int(metrics["x_top"])
    desc_bot = int(metrics["desc_bot"])
    stem_w = float(metrics["stem_w"])
    thin_w = float(metrics["thin_w"])

    shaft = prims["shaft"]
    bowl_o = prims["bowl_o"]
    diaeresis = prims["diaeresis"]
    breve = prims["breve"]

    def get_scaled(ch: str, w_scale: float, h_target: int, stem_ratio: float = 0.92) -> Optional[np.ndarray]:
        m = _get_cap(caps, ch)
        if m is None:
            return None
        src = extract_crop(m, cap_top, baseline)
        return resize_and_compensate(src, max(1, int(round(src.shape[1] * w_scale))), h_target, stem_w, stem_ratio)

    def get_scaled_with_tail(ch: str, w_scale: float, body_h: int, stem_ratio: float = 0.92) -> Optional[Tuple[np.ndarray, int]]:
        m = _get_cap(caps, ch)
        if m is None:
            return None
        crop, tail_drop = make_descender_body_crop(m, cap_top, baseline)
        scale_y = body_h / float(max(1, cap_h))
        new_h = max(1, int(round(crop.shape[0] * scale_y)))
        new_w = max(1, int(round(crop.shape[1] * w_scale)))
        scaled_tail = int(round(tail_drop * scale_y))
        part = resize_and_compensate(crop, new_w, new_h, stem_w, stem_ratio)
        return part, scaled_tail

    def build_round_e_mask() -> Optional[np.ndarray]:
        return build_lowercase_e_glyph(bowl_o, stem_w, thin_w, work_size, baseline)

    w_scale = float(metrics.get("w_scale", 0.74))
    out: Dict[str, np.ndarray] = {}
    cx = work_size // 2

    # Оптические коэффициенты ширины строчных относительно базового w_scale (по умолчанию 0.74 -> ~0.72–0.78)
    width_map = {
        "в": w_scale * 1.00, "г": w_scale * 0.97, "ж": w_scale * 1.05, "з": w_scale * 0.97, "и": w_scale * 1.00,
        "к": w_scale * 1.00, "л": w_scale * 1.00, "м": w_scale * 1.05, "н": w_scale * 1.00, "о": w_scale * 0.99,
        "п": w_scale * 1.00, "с": w_scale * 0.99, "т": w_scale * 1.00, "х": w_scale * 1.00, "ч": w_scale * 0.99,
        "ш": w_scale * 1.05, "ъ": w_scale * 1.03, "ы": w_scale * 1.03, "ь": w_scale * 1.00, "э": w_scale * 0.99,
        "ю": w_scale * 1.05, "я": w_scale * 1.00, "а": w_scale * 1.00, "е": w_scale * 0.99, "б": w_scale * 1.00,
    }

    for ch in CYR_LOWER:
        canvas = np.zeros((work_size, work_size), dtype=np.uint8)

        if ch == "а" and style == "classic":
            off = int(round(stem_w * 0.26))
            w_tot = bowl_o.shape[1] + off
            x0 = cx - w_tot // 2
            place_on_canvas(canvas, bowl_o, x0, baseline)
            _draw_textured_stem(
                canvas, shaft, x0 + w_tot - stem_w * 0.44, x_top, baseline,
                stem_w * 0.86, thin_w,
                top_left_serif=0.0, top_right_serif=0.12,
                bot_left_serif=0.0, bot_right_serif=0.36,
            )

        elif ch == "е" and style == "classic":
            e_mask = build_round_e_mask()
            if e_mask is None:
                continue
            place_on_canvas(canvas, e_mask, cx - e_mask.shape[1] // 2, baseline)

        elif ch == "ё":
            if style == "classic":
                e_base = build_round_e_mask()
            else:
                e_base = get_scaled("Е", w_scale * 0.99, x_height, 0.92)
            if e_base is None:
                continue
            place_on_canvas(canvas, e_base, cx - e_base.shape[1] // 2, baseline)
            gap = max(6, int(round(stem_w * 0.55)))
            place_on_canvas(canvas, diaeresis, cx - diaeresis.shape[1] // 2, x_top - gap)

        elif ch == "й":
            i_base = get_scaled("И", w_scale * 1.00, x_height, 0.92)
            if i_base is None:
                continue
            place_on_canvas(canvas, i_base, cx - i_base.shape[1] // 2, baseline)
            gap = max(5, int(round(stem_w * 0.45)))
            place_on_canvas(canvas, breve, cx - breve.shape[1] // 2, x_top - gap)

        elif ch == "б" and style == "classic":
            canvas = build_cyrillic_b_glyph(bowl_o, shaft, stem_w, thin_w, metrics, work_size)

        elif ch == "р":
            off = int(round(stem_w * 0.30))
            w_tot = bowl_o.shape[1] + off
            x0 = cx - w_tot // 2
            place_on_canvas(canvas, bowl_o, x0 + off, baseline)
            _draw_textured_stem(
                canvas, shaft, x0 + stem_w * 0.44, x_top, desc_bot,
                stem_w * 0.86, thin_w,
                top_left_serif=0.36, top_right_serif=0.0,
                bot_left_serif=0.38, bot_right_serif=0.38,
            )

        elif ch == "у":
            canvas = build_lowercase_y_glyph(shaft, stem_w, thin_w, metrics, work_size)

        elif ch == "ф":
            f_cap = get_scaled("Ф", w_scale * 1.03, x_height, 0.91)
            canvas = build_cyrillic_f_glyph(f_cap, bowl_o, shaft, stem_w, thin_w, metrics, work_size)

        elif ch in ("ц", "щ", "д"):
            res = get_scaled_with_tail(ch.upper(), w_scale * 1.03, x_height, 0.92)
            if res is None:
                continue
            part, _ = res
            # Выравниваем верхнюю кромку строго по синей линии x_top, а хвостики естественно уходят ниже baseline
            place_on_canvas(canvas, part, cx - part.shape[1] // 2, x_top, align_bottom=False)

        else:
            ws = width_map.get(ch, 0.88)
            part = get_scaled(ch.upper(), ws, x_height, 0.92)
            if part is None:
                continue
            place_on_canvas(canvas, part, cx - part.shape[1] // 2, baseline)

        out[ch] = finalize_glyph(canvas, work_size, out_size, blur_radius, smooth)

    return out


# ==============================================================================
# Генерация цифр (0–9) и знаков препинания / пунктуации методом донорской сборки
# ==============================================================================

def _stroke_broad_nib_line(
    canvas: np.ndarray,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    rx: float,
    ry: float,
    taper_end: float = 1.0,
    steps: int = 80,
) -> None:
    """Рисует прямой штрих плоским пером (толстые вертикали rx, тонкие горизонтали ry)."""
    mx = (p0[0] + p1[0]) * 0.5
    my = (p0[1] + p1[1]) * 0.5
    _stroke_broad_nib_bezier(canvas, p0, (mx, my), (mx, my), p1, rx=rx, ry=ry, taper_end=taper_end, steps=steps)


def _draw_broad_nib_ellipse_ring(
    target_w: int,
    target_h: int,
    rx_stroke: float,
    ry_stroke: float,
) -> np.ndarray:
    """Рисует чистый антиквенный овал (толстые бока, тонкие верх и низ) с гарантированным просветом."""
    tw = max(12, int(round(target_w)))
    th = max(12, int(round(target_h)))
    sx = max(2.0, min(rx_stroke, tw * 0.24))
    sy = max(1.6, min(ry_stroke, th * 0.22))
    img = np.zeros((th, tw), dtype=np.uint8)
    cx_e = (tw - 1) / 2.0
    cy_e = (th - 1) / 2.0
    rx_p = max(2.0, tw / 2.0 - sx - 0.5)
    ry_p = max(2.0, th / 2.0 - sy - 0.5)
    steps = 140
    for i in range(steps + 1):
        ang = (2.0 * np.pi * i) / float(steps)
        px = cx_e + rx_p * np.cos(ang)
        py = cy_e + ry_p * np.sin(ang)
        cv2.ellipse(
            img,
            (int(round(px)), int(round(py))),
            (max(1, int(round(sx))), max(1, int(round(sy)))),
            0, 0, 360, 255, -1,
        )
    return trim_mask(img)


def _make_donor_ring(
    caps: Dict[str, np.ndarray],
    metrics: Dict[str, float],
    target_w: float,
    target_h: float,
    stem_ratio: float = 0.86,
) -> np.ndarray:
    """
    Масштабирует донорскую O/О под заданные габариты (сохраняя живую фактуру оттиска).
    Если внутренний просвет слишком сжался при сильном уменьшении, аккуратно переключается
    на плоское антиквенное перо с теми же пропорциями stem_w/thin_w.
    """
    cap_top = int(metrics["cap_top"])
    baseline = int(metrics["baseline"])
    stem_w = float(metrics["stem_w"])
    thin_w = float(metrics["thin_w"])
    tw = max(10, int(round(target_w)))
    th = max(10, int(round(target_h)))

    o_src = _get_cap(caps, "O")
    if o_src is not None:
        o_crop = extract_crop(o_src, cap_top, baseline)
        # Сначала пробуем чистый ресайз без избыточной дилатации, чтобы не залить очко
        interp = cv2.INTER_CUBIC if (tw > o_crop.shape[1] or th > o_crop.shape[0]) else cv2.INTER_AREA
        cand = cv2.resize(o_crop, (tw, th), interpolation=interp)
        _, cand = cv2.threshold(cand, 127, 255, cv2.THRESH_BINARY)
        # При сильном уменьшении слегка добираем вес только если очко остаётся открытым
        avg_scale = (tw / float(max(1, o_crop.shape[1])) + th / float(max(1, o_crop.shape[0]))) * 0.5
        desired_diff = stem_w * stem_ratio - stem_w * avg_scale
        if desired_diff > 1.8:
            comp = resize_and_compensate(o_crop, tw, th, stem_w, min(stem_ratio, 0.84))
            ch, cw = comp.shape
            mid_comp = comp[int(ch * 0.36):int(ch * 0.64), int(cw * 0.36):int(cw * 0.64)]
            if mid_comp.size > 0 and float(np.mean(mid_comp == 0)) >= 0.38:
                cand = comp
        ch, cw = cand.shape
        mid = cand[int(ch * 0.35):int(ch * 0.65), int(cw * 0.35):int(cw * 0.65)]
        if mid.size > 0 and float(np.mean(mid == 0)) >= 0.25:
            return trim_mask(cand)

    return _draw_broad_nib_ellipse_ring(
        tw, th,
        rx_stroke=max(2.0, stem_w * stem_ratio * 0.44),
        ry_stroke=max(1.5, thin_w * stem_ratio * 0.44),
    )


def _make_donor_bar(
    prims: Dict[str, np.ndarray],
    target_w: float,
    target_h: float,
    stem_w: float,
) -> np.ndarray:
    """Масштабирует донорскую перекладину (из H/Н) под тире, дефис, знак равенства и подчёркивание."""
    tw = max(4, int(round(target_w)))
    th = max(3, int(round(target_h)))
    bar = prims.get("crossbar")
    if bar is not None and bar.size > 0:
        interp = cv2.INTER_CUBIC if (tw > bar.shape[1] or th > bar.shape[0]) else cv2.INTER_AREA
        res = cv2.resize(bar, (tw, th), interpolation=interp)
        _, res = cv2.threshold(res, 120, 255, cv2.THRESH_BINARY)
        res = trim_mask(res)
        if res.size > 0:
            # Доводим до нужной высоты, если trim_mask подрезал слишком тонкий край
            if res.shape[0] < max(2, th - 2):
                res = cv2.resize(res, (max(4, res.shape[1]), th), interpolation=cv2.INTER_LINEAR)
                _, res = cv2.threshold(res, 120, 255, cv2.THRESH_BINARY)
            return res
    return np.full((th, tw), 255, dtype=np.uint8)


def _make_comma_shape(sw: float, tw: float, drop_h: float, flipped: bool = False) -> np.ndarray:
    """Рисует классическую каплевидную запятую (используется для , ; ' \" “ ” „)."""
    dot_r = max(3.0, sw * 0.50)
    dh = max(dot_r * 2.4, drop_h)
    pad = int(round(dot_r)) + 4
    w = int(round(dot_r * 2.6)) + pad * 2
    h = int(round(dh + dot_r * 1.4)) + pad
    img = np.zeros((h, w), dtype=np.uint8)

    head_cx = w * 0.58
    head_cy = pad * 0.5 + dot_r
    cv2.circle(img, (int(round(head_cx)), int(round(head_cy))), int(round(dot_r)), 255, -1)
    tip_x = head_cx - dot_r * 1.15
    tip_y = head_cy + dh * 0.90
    _stroke_broad_nib_bezier(
        img,
        (head_cx + dot_r * 0.34, head_cy + dot_r * 0.12),
        (head_cx + dot_r * 0.38, head_cy + dh * 0.52),
        (head_cx - dot_r * 0.16, head_cy + dh * 0.78),
        (tip_x, tip_y),
        rx=max(1.5, dot_r * 0.42),
        ry=max(1.5, tw * 0.34),
        taper_end=0.42,
        steps=70,
    )
    if flipped:
        img = cv2.rotate(img, cv2.ROTATE_180)
    return trim_mask(img)


def _draw_textured_diag_bar(
    canvas: np.ndarray,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    thickness: float,
) -> None:
    """Рисует ровную диагональную полосу (для /, \\, #, 4, 7, % и №) с чистыми срезами."""
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    length = float(np.hypot(dx, dy))
    if length < 1.0:
        return
    nx = -dy / length * (thickness * 0.5)
    ny = dx / length * (thickness * 0.5)
    pts = np.array([
        [int(round(p0[0] + nx)), int(round(p0[1] + ny))],
        [int(round(p0[0] - nx)), int(round(p0[1] - ny))],
        [int(round(p1[0] - nx)), int(round(p1[1] - ny))],
        [int(round(p1[0] + nx)), int(round(p1[1] + ny))],
    ], dtype=np.int32)
    cv2.fillConvexPoly(canvas, pts, 255)


def _build_digit_six(
    caps: Dict[str, np.ndarray],
    metrics: Dict[str, float],
    work_size: int,
    num_w: float,
) -> np.ndarray:
    """Собирает классическую цифру '6' из донорского овала O/О и плавной верхней дуги с каплей."""
    cap_top = int(metrics["cap_top"])
    baseline = int(metrics["baseline"])
    cap_h = int(metrics["cap_h"])
    stem_w = float(metrics["stem_w"])
    thin_w = float(metrics["thin_w"])
    sw = max(6.0, stem_w * 0.90)
    tw = max(3.0, thin_w)
    over = cap_h * 0.02
    cx = work_size // 2
    canvas = np.zeros((work_size, work_size), dtype=np.uint8)

    bowl_h = cap_h * 0.56
    bowl = _make_donor_ring(caps, metrics, num_w * 0.98, bowl_h, stem_ratio=0.88)
    bw, bh = bowl.shape[1], bowl.shape[0]
    bx = cx - bw / 2.0
    place_on_canvas(canvas, bowl, bx, baseline + over)

    left_cx = bx + sw * 0.42
    top_y = cap_top - over
    tip_x = bx + bw * 0.84
    tip_y = top_y + cap_h * 0.14
    _stroke_broad_nib_bezier(
        canvas,
        (left_cx, baseline - bh * 0.48),
        (left_cx - sw * 0.14, top_y + cap_h * 0.06),
        (cx - bw * 0.04, top_y + tw * 0.25),
        (tip_x, tip_y),
        rx=sw * 0.46,
        ry=tw * 0.46,
        taper_end=0.92,
    )
    cv2.circle(
        canvas,
        (int(round(tip_x - sw * 0.06)), int(round(tip_y + sw * 0.04))),
        max(3, int(round(sw * 0.40))),
        255,
        -1,
    )
    return canvas


def _build_donor_s_curve(
    canvas: np.ndarray,
    cx: float,
    y_top: float,
    y_bot: float,
    width: float,
    sw: float,
    tw: float,
) -> None:
    """Гладкая антиквенная S-кривая (резерв для '$' и основа для '§')."""
    h = y_bot - y_top
    lx = cx - width * 0.44
    rx = cx + width * 0.44
    mid_y = y_top + h * 0.48
    _stroke_broad_nib_bezier(
        canvas,
        (rx - sw * 0.10, y_top + h * 0.17),
        (rx - sw * 0.08, y_top + tw * 0.10),
        (lx + sw * 0.08, y_top + tw * 0.10),
        (lx + sw * 0.08, y_top + h * 0.26),
        rx=sw * 0.46, ry=tw * 0.46,
    )
    _stroke_broad_nib_bezier(
        canvas,
        (lx + sw * 0.08, y_top + h * 0.26),
        (lx + sw * 0.08, mid_y - h * 0.06),
        (rx - sw * 0.04, mid_y + h * 0.06),
        (rx - sw * 0.04, y_bot - h * 0.26),
        rx=sw * 0.48, ry=tw * 0.44,
    )
    _stroke_broad_nib_bezier(
        canvas,
        (rx - sw * 0.04, y_bot - h * 0.26),
        (rx - sw * 0.04, y_bot - tw * 0.10),
        (lx + sw * 0.04, y_bot - tw * 0.10),
        (lx + sw * 0.04, y_bot - h * 0.17),
        rx=sw * 0.46, ry=tw * 0.46,
    )
    cv2.circle(canvas, (int(round(rx - sw * 0.14)), int(round(y_top + h * 0.18))), max(2, int(round(sw * 0.34))), 255, -1)
    cv2.circle(canvas, (int(round(lx + sw * 0.10)), int(round(y_bot - h * 0.18))), max(2, int(round(sw * 0.34))), 255, -1)


def generate_digits(
    caps: Dict[str, np.ndarray],
    prims: Dict[str, np.ndarray],
    metrics: Dict[str, float],
    work_size: int,
    out_size: int,
    blur_radius: int,
    smooth: bool,
) -> Dict[str, np.ndarray]:
    """Генерирует цифры 0–9 (lining figures на высоту cap_h) методом донорской сборки."""
    cap_top = int(metrics["cap_top"])
    baseline = int(metrics["baseline"])
    cap_h = int(metrics["cap_h"])
    stem_w = float(metrics["stem_w"])
    thin_w = float(metrics["thin_w"])
    shaft = prims["shaft"]

    sw = max(6.0, stem_w * 0.90)
    tw = max(3.0, thin_w)
    over = cap_h * 0.02
    cx = work_size // 2

    # Единая гармоничная табличная ширина цифр, адаптированная к пропорциям O/О
    o_src = _get_cap(caps, "O")
    if o_src is not None:
        o_crop = extract_crop(o_src, cap_top, baseline)
        o_aspect = o_crop.shape[1] / float(max(1, o_crop.shape[0]))
        num_w = cap_h * max(0.56, min(0.72, o_aspect * 0.72))
    else:
        num_w = cap_h * 0.62

    out: Dict[str, np.ndarray] = {}
    six_cache: Optional[np.ndarray] = None

    for ch in DIGITS:
        canvas = np.zeros((work_size, work_size), dtype=np.uint8)

        if ch == "0":
            ring = _make_donor_ring(caps, metrics, num_w * 1.00, cap_h + over * 2.0, stem_ratio=0.92)
            place_on_canvas(canvas, ring, cx - ring.shape[1] / 2.0, baseline + over)

        elif ch == "1":
            stem_cx = cx + sw * 0.14
            _draw_textured_stem(
                canvas, shaft, stem_cx, cap_top, baseline, sw * 1.02, tw,
                top_left_serif=0.0, top_right_serif=0.0,
                bot_left_serif=0.58, bot_right_serif=0.58,
            )
            # Классический скошенный верхний флаг единицы
            _stroke_broad_nib_bezier(
                canvas,
                (stem_cx + sw * 0.12, cap_top + tw * 0.35),
                (stem_cx - sw * 0.32, cap_top + cap_h * 0.08),
                (stem_cx - sw * 0.90, cap_top + cap_h * 0.16),
                (stem_cx - sw * 1.38, cap_top + cap_h * 0.20),
                rx=sw * 0.36,
                ry=tw * 0.44,
                taper_end=0.70,
                steps=64,
            )

        elif ch == "2":
            lx = cx - num_w * 0.48
            rx = cx + num_w * 0.48
            top_y = cap_top - over
            # Верхняя дуга с каплей слева
            tip_x = lx + sw * 0.36
            tip_y = top_y + cap_h * 0.21
            _stroke_broad_nib_bezier(
                canvas,
                (tip_x, tip_y),
                (lx + num_w * 0.06, top_y + tw * 0.15),
                (rx - num_w * 0.06, top_y + tw * 0.05),
                (rx - sw * 0.28, top_y + cap_h * 0.26),
                rx=sw * 0.47,
                ry=tw * 0.45,
            )
            cv2.circle(canvas, (int(round(tip_x + sw * 0.06)), int(round(tip_y + sw * 0.04))), max(3, int(round(sw * 0.40))), 255, -1)
            # Плавный диагональный спуск к основанию
            _stroke_broad_nib_bezier(
                canvas,
                (rx - sw * 0.28, top_y + cap_h * 0.26),
                (rx - sw * 0.22, top_y + cap_h * 0.56),
                (lx + num_w * 0.24, baseline - cap_h * 0.24),
                (lx + sw * 0.10, baseline - tw * 0.40),
                rx=sw * 0.48,
                ry=tw * 0.46,
            )
            # Устойчивая нижняя база с небольшим взлётом справа
            bar_h = max(4.0, sw * 0.58)
            _draw_serif_rect(canvas, lx - sw * 0.06, rx + sw * 0.02, baseline - bar_h, baseline)
            pts = np.array([
                [int(round(rx - sw * 0.28)), int(round(baseline - bar_h))],
                [int(round(rx + sw * 0.08)), int(round(baseline - cap_h * 0.19))],
                [int(round(rx + sw * 0.14)), int(round(baseline - bar_h * 0.5))],
                [int(round(rx + sw * 0.02)), int(round(baseline))],
            ], dtype=np.int32)
            cv2.fillConvexPoly(canvas, pts, 255)

        elif ch == "3":
            lx = cx - num_w * 0.48
            rx = cx + num_w * 0.48
            top_y = cap_top - over
            mid_y = cap_top + cap_h * 0.45
            # Верхний полуовал
            top_tip_x = lx + sw * 0.36
            top_tip_y = top_y + cap_h * 0.18
            _stroke_broad_nib_bezier(
                canvas,
                (top_tip_x, top_tip_y),
                (lx + num_w * 0.12, top_y + tw * 0.10),
                (rx - num_w * 0.10, top_y + tw * 0.10),
                (rx - sw * 0.44, top_y + cap_h * 0.23),
                rx=sw * 0.44,
                ry=tw * 0.44,
            )
            _stroke_broad_nib_bezier(
                canvas,
                (rx - sw * 0.44, top_y + cap_h * 0.23),
                (rx - sw * 0.42, mid_y - cap_h * 0.06),
                (cx + num_w * 0.06, mid_y + tw * 0.02),
                (cx - num_w * 0.12, mid_y),
                rx=sw * 0.44,
                ry=tw * 0.42,
            )
            cv2.circle(canvas, (int(round(top_tip_x + sw * 0.05)), int(round(top_tip_y + sw * 0.04))), max(3, int(round(sw * 0.35))), 255, -1)
            # Нижний более широкий полуовал
            bot_tip_x = lx + sw * 0.34
            bot_tip_y = baseline - cap_h * 0.18
            _stroke_broad_nib_bezier(
                canvas,
                (cx - num_w * 0.12, mid_y),
                (rx - sw * 0.02, mid_y - tw * 0.04),
                (rx + sw * 0.02, baseline + over - cap_h * 0.24),
                (rx - sw * 0.22, baseline + over - cap_h * 0.16),
                rx=sw * 0.48,
                ry=tw * 0.44,
            )
            _stroke_broad_nib_bezier(
                canvas,
                (rx - sw * 0.22, baseline + over - cap_h * 0.16),
                (rx - num_w * 0.22, baseline + over - tw * 0.05),
                (lx + num_w * 0.12, baseline + over - tw * 0.06),
                (bot_tip_x, bot_tip_y),
                rx=sw * 0.44,
                ry=tw * 0.46,
            )
            cv2.circle(canvas, (int(round(bot_tip_x + sw * 0.06)), int(round(bot_tip_y - sw * 0.04))), max(3, int(round(sw * 0.39))), 255, -1)

        elif ch == "4":
            lx = cx - num_w * 0.52
            rx = cx + num_w * 0.52
            stem_cx = cx + num_w * 0.18
            cross_y = baseline - cap_h * 0.28
            _draw_textured_stem(
                canvas, shaft, stem_cx, cap_top, baseline, sw * 0.96, tw,
                top_left_serif=0.0, top_right_serif=0.0,
                bot_left_serif=0.42, bot_right_serif=0.42,
            )
            # Диагональное плечо сверху вниз-влево
            _draw_textured_diag_bar(
                canvas,
                (stem_cx + sw * 0.04, cap_top + tw * 0.35),
                (lx + sw * 0.14, cross_y + tw * 0.04),
                max(4.0, tw * 1.15),
            )
            # Горизонтальная перекладина (донор H/Н), точно по центру cross_y
            bar = _make_donor_bar(prims, (rx - lx) * 1.02, max(4.0, sw * 0.54), stem_w)
            place_on_canvas(canvas, bar, lx, cross_y - bar.shape[0] * 0.5, align_bottom=False)
            # Лёгкая верхняя острая шапка на соединении
            top_pts = np.array([
                [int(round(stem_cx - sw * 0.46)), int(round(cap_top))],
                [int(round(stem_cx + sw * 0.48)), int(round(cap_top))],
                [int(round(stem_cx - sw * 0.46)), int(round(cap_top + cap_h * 0.16))],
            ], dtype=np.int32)
            cv2.fillConvexPoly(canvas, top_pts, 255)

        elif ch == "5":
            lx = cx - num_w * 0.48
            rx = cx + num_w * 0.48
            bar_h = max(4.0, sw * 0.56)
            # Верхняя полка с мягким правым взлётом
            _draw_serif_rect(canvas, lx + sw * 0.16, rx - sw * 0.10, cap_top, cap_top + bar_h)
            pts_flag = np.array([
                [int(round(rx - sw * 0.24)), int(round(cap_top + bar_h))],
                [int(round(rx - sw * 0.06)), int(round(cap_top - over * 0.6))],
                [int(round(rx + sw * 0.00)), int(round(cap_top + bar_h * 0.65))],
            ], dtype=np.int32)
            cv2.fillConvexPoly(canvas, pts_flag, 255)
            # Короткая левая стойка до талии
            waist_y = cap_top + cap_h * 0.42
            _draw_textured_diag_bar(
                canvas,
                (lx + sw * 0.24, cap_top + bar_h * 0.5),
                (lx + sw * 0.18, waist_y + tw * 0.18),
                max(4.5, tw * 1.26),
            )
            # Нижний округлый полуовал с каплей
            tip_x = lx + sw * 0.30
            tip_y = baseline - cap_h * 0.18
            _stroke_broad_nib_bezier(
                canvas,
                (lx + sw * 0.14, waist_y),
                (cx + num_w * 0.26, waist_y - cap_h * 0.12),
                (rx + sw * 0.04, baseline - cap_h * 0.44),
                (rx - sw * 0.18, baseline - cap_h * 0.20),
                rx=sw * 0.48,
                ry=tw * 0.44,
            )
            _stroke_broad_nib_bezier(
                canvas,
                (rx - sw * 0.18, baseline - cap_h * 0.20),
                (rx - num_w * 0.22, baseline + over - tw * 0.05),
                (lx + num_w * 0.12, baseline + over - tw * 0.06),
                (tip_x, tip_y),
                rx=sw * 0.44,
                ry=tw * 0.46,
            )
            cv2.circle(canvas, (int(round(tip_x + sw * 0.06)), int(round(tip_y - sw * 0.04))), max(3, int(round(sw * 0.40))), 255, -1)

        elif ch == "6":
            six_cache = _build_digit_six(caps, metrics, work_size, num_w)
            canvas = six_cache.copy()

        elif ch == "7":
            lx = cx - num_w * 0.50
            rx = cx + num_w * 0.50
            bar_h = max(4.0, sw * 0.60)
            _draw_serif_rect(canvas, lx - sw * 0.04, rx + sw * 0.04, cap_top, cap_top + bar_h)
            # Левая нисходящая засечка-клювик
            beak = np.array([
                [int(round(lx - sw * 0.08)), int(round(cap_top + bar_h * 0.5))],
                [int(round(lx - sw * 0.04)), int(round(cap_top))],
                [int(round(lx + sw * 0.28)), int(round(cap_top + bar_h))],
                [int(round(lx - sw * 0.06)), int(round(cap_top + cap_h * 0.19))],
            ], dtype=np.int32)
            cv2.fillConvexPoly(canvas, beak, 255)
            # Плавный диагональный ствол вниз-влево
            _stroke_broad_nib_bezier(
                canvas,
                (rx - sw * 0.14, cap_top + bar_h * 0.60),
                (rx - num_w * 0.34, cap_top + cap_h * 0.36),
                (cx - num_w * 0.18, baseline - cap_h * 0.28),
                (cx - num_w * 0.16, baseline - tw * 0.20),
                rx=sw * 0.48,
                ry=tw * 0.44,
                taper_end=0.88,
            )

        elif ch == "8":
            bot_h = cap_h * 0.545
            top_h = cap_h * 0.515
            bot_ring = _make_donor_ring(caps, metrics, num_w * 1.02, bot_h, stem_ratio=0.84)
            top_ring = _make_donor_ring(caps, metrics, num_w * 0.87, top_h, stem_ratio=0.84)
            place_on_canvas(canvas, bot_ring, cx - bot_ring.shape[1] / 2.0, baseline + over)
            # Перекрываем кольца примерно на толщину тонкого горизонтального штриха -> цельная талия
            waist_y = cap_top - over + top_ring.shape[0]
            place_on_canvas(canvas, top_ring, cx - top_ring.shape[1] / 2.0, waist_y)

        elif ch == "9":
            if six_cache is None:
                six_cache = _build_digit_six(caps, metrics, work_size, num_w)
            rot = cv2.rotate(six_cache, cv2.ROTATE_180)
            rot_trim = trim_mask(rot)
            # Центрируем точно по оптическому коридору [cap_top - over, baseline + over]
            target_h = int(round(cap_h + over * 2.0))
            if rot_trim.shape[0] != target_h:
                rot_trim = cv2.resize(
                    rot_trim,
                    (max(6, int(round(rot_trim.shape[1] * (target_h / float(max(1, rot_trim.shape[0])))))), target_h),
                    interpolation=cv2.INTER_AREA if rot_trim.shape[0] > target_h else cv2.INTER_CUBIC,
                )
                _, rot_trim = cv2.threshold(rot_trim, 127, 255, cv2.THRESH_BINARY)
            place_on_canvas(canvas, rot_trim, cx - rot_trim.shape[1] / 2.0, baseline + over)

        out[ch] = finalize_glyph(canvas, work_size, out_size, blur_radius, smooth)

    return out


def generate_punctuation(
    caps: Dict[str, np.ndarray],
    prims: Dict[str, np.ndarray],
    metrics: Dict[str, float],
    work_size: int,
    out_size: int,
    blur_radius: int,
    smooth: bool,
) -> Dict[str, np.ndarray]:
    """Генерирует 42 знака препинания и типографских символа методом донорской сборки."""
    cap_top = int(metrics["cap_top"])
    baseline = int(metrics["baseline"])
    cap_h = int(metrics["cap_h"])
    x_height = int(metrics["x_height"])
    x_top = int(metrics["x_top"])
    desc_bot = int(metrics["desc_bot"])
    stem_w = float(metrics["stem_w"])
    thin_w = float(metrics["thin_w"])
    shaft = prims["shaft"]
    bowl_o = prims["bowl_o"]

    sw = max(6.0, stem_w * 0.90)
    tw = max(3.0, thin_w)
    desc_h = max(16.0, float(desc_bot - baseline))
    mid_y = baseline - x_height * 0.48
    cx = work_size // 2

    dot_main = make_ellipse_dot(stem_w * 1.12)
    dot_sm = make_ellipse_dot(stem_w * 0.88)
    comma_std = _make_comma_shape(sw, tw, desc_h * 0.78, flipped=False)
    comma_up = _make_comma_shape(sw, tw, desc_h * 0.78, flipped=True)
    quote_drop = _make_comma_shape(sw * 0.84, tw * 0.86, cap_h * 0.25, flipped=False)
    quote_up = _make_comma_shape(sw * 0.84, tw * 0.86, cap_h * 0.25, flipped=True)

    def _draw_chevron_pair(target: np.ndarray, direction: float) -> None:
        # direction = -1 для «, +1 для »
        ch_h = x_height * 0.62
        arm_dx = ch_h * 0.43
        gap = max(sw * 1.20, ch_h * 0.42)
        y1 = mid_y - ch_h * 0.5
        y2 = mid_y + ch_h * 0.5
        thick = max(3.0, tw * 1.04)
        for shift in (-gap * 0.5, gap * 0.5):
            tip_x = cx + shift + direction * arm_dx * 0.5
            back_x = cx + shift - direction * arm_dx * 0.5
            _draw_textured_diag_bar(target, (back_x, y1), (tip_x, mid_y), thick)
            _draw_textured_diag_bar(target, (tip_x, mid_y), (back_x, y2), thick)

    def _build_paren_left(target: np.ndarray) -> None:
        y1 = cap_top - cap_h * 0.02
        y2 = baseline + desc_h * 0.38
        ym = (y1 + y2) * 0.5
        px_out = cx - cap_h * 0.14
        px_in = cx + cap_h * 0.14
        _stroke_broad_nib_bezier(
            target,
            (px_in, y1),
            (px_out - sw * 0.20, y1 + (ym - y1) * 0.35),
            (px_out - sw * 0.20, ym),
            (px_out, ym),
            rx=sw * 0.44, ry=tw * 0.38, taper_end=1.0,
        )
        _stroke_broad_nib_bezier(
            target,
            (px_out, ym),
            (px_out - sw * 0.20, ym),
            (px_out - sw * 0.20, y2 - (y2 - ym) * 0.35),
            (px_in, y2),
            rx=sw * 0.44, ry=tw * 0.38, taper_end=0.45,
        )

    def _build_brace_left(target: np.ndarray) -> None:
        y1 = cap_top - cap_h * 0.02
        y2 = baseline + desc_h * 0.38
        ym = (y1 + y2) * 0.5
        x_in = cx + cap_h * 0.15
        x_mid = cx + cap_h * 0.01
        x_tip = cx - cap_h * 0.16
        # Верхняя половина
        _stroke_broad_nib_bezier(
            target,
            (x_in, y1),
            (x_mid - sw * 0.10, y1),
            (x_mid, y1 + (ym - y1) * 0.22),
            (x_mid, y1 + (ym - y1) * 0.54),
            rx=sw * 0.38, ry=tw * 0.38,
        )
        _stroke_broad_nib_bezier(
            target,
            (x_mid, y1 + (ym - y1) * 0.54),
            (x_mid, ym - (ym - y1) * 0.16),
            (x_mid - sw * 0.15, ym),
            (x_tip, ym),
            rx=sw * 0.38, ry=tw * 0.36, taper_end=0.72,
        )
        # Нижняя половина
        _stroke_broad_nib_bezier(
            target,
            (x_tip, ym),
            (x_mid - sw * 0.15, ym),
            (x_mid, ym + (y2 - ym) * 0.16),
            (x_mid, ym + (y2 - ym) * 0.46),
            rx=sw * 0.38, ry=tw * 0.36,
        )
        _stroke_broad_nib_bezier(
            target,
            (x_mid, ym + (y2 - ym) * 0.46),
            (x_mid, y2 - (y2 - ym) * 0.22),
            (x_mid - sw * 0.10, y2),
            (x_in, y2),
            rx=sw * 0.38, ry=tw * 0.38, taper_end=0.80,
        )

    out: Dict[str, np.ndarray] = {}

    for ch in PUNCT_CHARS:
        canvas = np.zeros((work_size, work_size), dtype=np.uint8)

        if ch == ".":
            place_on_canvas(canvas, dot_main, cx - dot_main.shape[1] / 2.0, baseline + max(1, int(round(stem_w * 0.08))))

        elif ch == ",":
            place_on_canvas(canvas, comma_std, cx - comma_std.shape[1] / 2.0, baseline + comma_std.shape[0] * 0.58)

        elif ch == ":":
            place_on_canvas(canvas, dot_main, cx - dot_main.shape[1] / 2.0, baseline + max(1, int(round(stem_w * 0.06))))
            place_on_canvas(canvas, dot_main, cx - dot_main.shape[1] / 2.0, baseline - x_height * 0.80 + dot_main.shape[0] * 0.5)

        elif ch == ";":
            place_on_canvas(canvas, dot_main, cx - dot_main.shape[1] / 2.0, baseline - x_height * 0.80 + dot_main.shape[0] * 0.5)
            place_on_canvas(canvas, comma_std, cx - comma_std.shape[1] / 2.0, baseline + comma_std.shape[0] * 0.58)

        elif ch == "!":
            place_on_canvas(canvas, dot_main, cx - dot_main.shape[1] / 2.0, baseline + max(1, int(round(stem_w * 0.06))))
            top_w = sw * 0.58
            bot_w = max(2.5, tw * 0.42)
            stem_bot = baseline - dot_main.shape[0] - max(6.0, sw * 0.60)
            pts = np.array([
                [int(round(cx - top_w)), int(round(cap_top))],
                [int(round(cx + top_w)), int(round(cap_top))],
                [int(round(cx + bot_w)), int(round(stem_bot))],
                [int(round(cx - bot_w)), int(round(stem_bot))],
            ], dtype=np.int32)
            cv2.fillConvexPoly(canvas, pts, 255)
            cv2.ellipse(canvas, (cx, int(round(cap_top + top_w * 0.35))), (max(2, int(round(top_w))), max(2, int(round(top_w * 0.45)))), 0, 0, 360, 255, -1)

        elif ch == "?":
            place_on_canvas(canvas, dot_main, cx - dot_main.shape[1] / 2.0, baseline + max(1, int(round(stem_w * 0.06))))
            qw = cap_h * 0.48
            lx = cx - qw * 0.50
            rx = cx + qw * 0.50
            top_y = cap_top - cap_h * 0.02
            stem_bot = baseline - dot_main.shape[0] - max(6.0, sw * 0.60)
            tip_x = lx + sw * 0.34
            tip_y = top_y + cap_h * 0.21
            _stroke_broad_nib_bezier(
                canvas,
                (tip_x, tip_y),
                (lx + qw * 0.04, top_y + tw * 0.12),
                (rx - qw * 0.02, top_y + tw * 0.04),
                (rx - sw * 0.22, top_y + cap_h * 0.24),
                rx=sw * 0.46, ry=tw * 0.45,
            )
            _stroke_broad_nib_bezier(
                canvas,
                (rx - sw * 0.22, top_y + cap_h * 0.24),
                (rx - sw * 0.14, top_y + cap_h * 0.48),
                (cx, top_y + cap_h * 0.50),
                (cx, stem_bot),
                rx=sw * 0.44, ry=tw * 0.42, taper_end=0.68,
            )
            cv2.circle(canvas, (int(round(tip_x + sw * 0.06)), int(round(tip_y + sw * 0.03))), max(3, int(round(sw * 0.39))), 255, -1)

        elif ch == "-":
            bar = _make_donor_bar(prims, cap_h * 0.34, max(4.0, tw * 1.12), stem_w)
            place_on_canvas(canvas, bar, cx - bar.shape[1] / 2.0, mid_y + bar.shape[0] / 2.0)

        elif ch == "–":
            bar = _make_donor_bar(prims, cap_h * 0.56, max(4.0, tw * 0.98), stem_w)
            place_on_canvas(canvas, bar, cx - bar.shape[1] / 2.0, mid_y + bar.shape[0] / 2.0)

        elif ch == "—":
            bar = _make_donor_bar(prims, cap_h * 0.84, max(4.0, tw * 0.96), stem_w)
            place_on_canvas(canvas, bar, cx - bar.shape[1] / 2.0, mid_y + bar.shape[0] / 2.0)

        elif ch == "_":
            bar = _make_donor_bar(prims, cap_h * 0.72, max(4.0, tw * 0.98), stem_w)
            place_on_canvas(canvas, bar, cx - bar.shape[1] / 2.0, baseline + desc_h * 0.44)

        elif ch == "…":
            gap = max(sw * 0.88, cap_h * 0.14)
            dw = dot_sm.shape[1]
            tot_w = dw * 3 + gap * 2
            x0 = cx - tot_w * 0.5
            for idx in range(3):
                place_on_canvas(canvas, dot_sm, x0 + idx * (dw + gap), baseline + max(1, int(round(stem_w * 0.06))))

        elif ch == "'":
            place_on_canvas(canvas, quote_drop, cx - quote_drop.shape[1] / 2.0, cap_top, align_bottom=False)

        elif ch == '"':
            # Прямые машинописные сужающиеся кавычки (отличны от типографских “ и ”)
            tick_h = cap_h * 0.28
            top_w = max(3.0, sw * 0.36)
            bot_w = max(1.8, tw * 0.28)
            gap = max(sw * 1.15, cap_h * 0.14)
            for sx in (-gap * 0.5, gap * 0.5):
                tx = cx + sx
                pts_q = np.array([
                    [int(round(tx - top_w)), int(round(cap_top))],
                    [int(round(tx + top_w)), int(round(cap_top))],
                    [int(round(tx + bot_w)), int(round(cap_top + tick_h))],
                    [int(round(tx - bot_w)), int(round(cap_top + tick_h))],
                ], dtype=np.int32)
                cv2.fillConvexPoly(canvas, pts_q, 255)

        elif ch == "“":
            gap = max(4.0, quote_up.shape[1] * 0.46)
            tot_w = quote_up.shape[1] * 2 + gap
            x0 = cx - tot_w * 0.5
            place_on_canvas(canvas, quote_up, x0, cap_top, align_bottom=False)
            place_on_canvas(canvas, quote_up, x0 + quote_up.shape[1] + gap, cap_top, align_bottom=False)

        elif ch == "”":
            gap = max(4.0, quote_drop.shape[1] * 0.46)
            tot_w = quote_drop.shape[1] * 2 + gap
            x0 = cx - tot_w * 0.5
            place_on_canvas(canvas, quote_drop, x0, cap_top, align_bottom=False)
            place_on_canvas(canvas, quote_drop, x0 + quote_drop.shape[1] + gap, cap_top, align_bottom=False)

        elif ch == "„":
            gap = max(4.0, quote_drop.shape[1] * 0.46)
            tot_w = quote_drop.shape[1] * 2 + gap
            x0 = cx - tot_w * 0.5
            y_b = baseline + quote_drop.shape[0] * 0.42
            place_on_canvas(canvas, quote_drop, x0, y_b)
            place_on_canvas(canvas, quote_drop, x0 + quote_drop.shape[1] + gap, y_b)

        elif ch == "«":
            _draw_chevron_pair(canvas, direction=-1.0)

        elif ch == "»":
            _draw_chevron_pair(canvas, direction=1.0)

        elif ch == "(":
            _build_paren_left(canvas)

        elif ch == ")":
            tmp = np.zeros_like(canvas)
            _build_paren_left(tmp)
            canvas = cv2.flip(tmp, 1)

        elif ch == "[":
            y1 = cap_top - cap_h * 0.02
            y2 = baseline + desc_h * 0.38
            stem_cx = cx - cap_h * 0.08
            arm_w = cap_h * 0.22
            _draw_textured_stem(canvas, shaft, stem_cx, y1, y2, sw * 0.78, tw)
            bar_h = max(3.0, tw * 0.96)
            _draw_serif_rect(canvas, stem_cx - sw * 0.36, stem_cx + arm_w, y1, y1 + bar_h)
            _draw_serif_rect(canvas, stem_cx - sw * 0.36, stem_cx + arm_w, y2 - bar_h, y2)

        elif ch == "]":
            y1 = cap_top - cap_h * 0.02
            y2 = baseline + desc_h * 0.38
            stem_cx = cx + cap_h * 0.08
            arm_w = cap_h * 0.22
            _draw_textured_stem(canvas, shaft, stem_cx, y1, y2, sw * 0.78, tw)
            bar_h = max(3.0, tw * 0.96)
            _draw_serif_rect(canvas, stem_cx - arm_w, stem_cx + sw * 0.36, y1, y1 + bar_h)
            _draw_serif_rect(canvas, stem_cx - arm_w, stem_cx + sw * 0.36, y2 - bar_h, y2)

        elif ch == "{":
            _build_brace_left(canvas)

        elif ch == "}":
            tmp = np.zeros_like(canvas)
            _build_brace_left(tmp)
            canvas = cv2.flip(tmp, 1)

        elif ch == "/":
            y1 = cap_top - cap_h * 0.02
            y2 = baseline + desc_h * 0.28
            dx = cap_h * 0.24
            _draw_textured_diag_bar(canvas, (cx + dx, y1), (cx - dx, y2), max(4.0, sw * 0.62))

        elif ch == "\\":
            y1 = cap_top - cap_h * 0.02
            y2 = baseline + desc_h * 0.28
            dx = cap_h * 0.24
            _draw_textured_diag_bar(canvas, (cx - dx, y1), (cx + dx, y2), max(4.0, sw * 0.62))

        elif ch == "|":
            y1 = cap_top - cap_h * 0.02
            y2 = baseline + desc_h * 0.34
            _draw_textured_stem(canvas, shaft, cx, y1, y2, sw * 0.72, tw)

        elif ch == "+":
            span = cap_h * 0.56
            bar = _make_donor_bar(prims, span, max(4.0, tw * 1.15), stem_w)
            place_on_canvas(canvas, bar, cx - bar.shape[1] / 2.0, mid_y + bar.shape[0] / 2.0)
            _draw_textured_stem(canvas, shaft, cx, mid_y - span * 0.5, mid_y + span * 0.5, max(4.0, tw * 1.15), tw)

        elif ch == "=":
            span = cap_h * 0.54
            bar_h = max(4.0, tw * 1.04)
            bar = _make_donor_bar(prims, span, bar_h, stem_w)
            off_y = max(bar_h * 1.18, x_height * 0.16)
            place_on_canvas(canvas, bar, cx - bar.shape[1] / 2.0, mid_y - off_y + bar.shape[0] / 2.0)
            place_on_canvas(canvas, bar, cx - bar.shape[1] / 2.0, mid_y + off_y + bar.shape[0] / 2.0)

        elif ch == "×":
            x_src = _get_cap(caps, "X")
            if x_src is not None:
                xc = extract_crop(x_src, cap_top, baseline)
                xh = max(16, int(round(x_height * 0.74)))
                xw = max(16, int(round(xc.shape[1] * (xh / float(max(1, xc.shape[0]))))))
                xp = resize_and_compensate(xc, xw, xh, stem_w, 0.88)
                place_on_canvas(canvas, xp, cx - xp.shape[1] / 2.0, mid_y + xp.shape[0] / 2.0)
            else:
                d = x_height * 0.34
                _draw_textured_diag_bar(canvas, (cx - d, mid_y - d), (cx + d, mid_y + d), max(4.0, tw * 1.12))
                _draw_textured_diag_bar(canvas, (cx + d, mid_y - d), (cx - d, mid_y + d), max(4.0, tw * 1.12))

        elif ch == "*":
            acy = cap_top + cap_h * 0.24
            r_out = cap_h * 0.21
            for k in range(5):
                ang = -np.pi * 0.5 + (2.0 * np.pi * k) / 5.0
                px = cx + r_out * np.cos(ang)
                py = acy + r_out * np.sin(ang)
                _draw_textured_diag_bar(canvas, (cx, acy), (px, py), max(2.5, tw * 0.72))
                cv2.circle(canvas, (int(round(px)), int(round(py))), max(2, int(round(sw * 0.22))), 255, -1)

        elif ch == "$":
            # Строго латинская S (не кириллическая С!)
            s_src = caps.get("S")
            if s_src is not None:
                sc = extract_crop(s_src, cap_top, baseline)
                sh = int(round(cap_h * 0.94))
                sw_s = max(14, int(round(sc.shape[1] * (sh / float(max(1, sc.shape[0]))) * 0.94)))
                sp = resize_and_compensate(sc, sw_s, sh, stem_w, 0.90)
                place_on_canvas(canvas, sp, cx - sp.shape[1] / 2.0, baseline - cap_h * 0.03)
            else:
                _build_donor_s_curve(canvas, cx, cap_top + cap_h * 0.03, baseline - cap_h * 0.03, cap_h * 0.56, sw * 0.90, tw)
            _draw_textured_stem(
                canvas, shaft, cx,
                cap_top - cap_h * 0.11, baseline + cap_h * 0.11,
                max(4.0, tw * 1.05), tw,
            )

        elif ch == "%":
            y1 = cap_top + cap_h * 0.02
            y2 = baseline - cap_h * 0.02
            _draw_textured_diag_bar(canvas, (cx + cap_h * 0.26, y1), (cx - cap_h * 0.26, y2), max(4.0, tw * 1.15))
            ring_sz = cap_h * 0.34
            ring = _make_donor_ring(caps, metrics, ring_sz * 0.94, ring_sz, stem_ratio=0.78)
            place_on_canvas(canvas, ring, cx - cap_h * 0.38, y1 + ring.shape[0], align_bottom=True)
            place_on_canvas(canvas, ring, cx + cap_h * 0.38 - ring.shape[1], y2, align_bottom=True)

        elif ch == "#":
            h_top = cap_top + cap_h * 0.08
            h_bot = baseline - cap_h * 0.04
            dx_tilt = cap_h * 0.09
            col_gap = cap_h * 0.23
            for sx in (-col_gap * 0.5, col_gap * 0.5):
                _draw_textured_diag_bar(canvas, (cx + sx + dx_tilt, h_top), (cx + sx - dx_tilt, h_bot), max(4.0, sw * 0.58))
            bar_w = cap_h * 0.66
            bar_h = max(4.0, tw * 1.02)
            row_gap = (h_bot - h_top) * 0.32
            ym = (h_top + h_bot) * 0.5
            bar = _make_donor_bar(prims, bar_w, bar_h, stem_w)
            place_on_canvas(canvas, bar, cx - bar.shape[1] / 2.0, ym - row_gap * 0.5 + bar.shape[0] / 2.0)
            place_on_canvas(canvas, bar, cx - bar.shape[1] / 2.0, ym + row_gap * 0.5 + bar.shape[0] / 2.0)

        elif ch == "@":
            # Внешняя дуга вокруг миниатюрной строчной 'a' из донорского bowl_o
            ac_y = baseline - x_height * 0.58
            r_out = cap_h * 0.46
            # Овал внутри
            a_h = cap_h * 0.42
            a_w = a_h * 0.78
            a_ring = _make_donor_ring(caps, metrics, a_w, a_h, stem_ratio=0.78)
            ax0 = cx - a_ring.shape[1] * 0.54
            ay_b = ac_y + a_ring.shape[0] * 0.46
            place_on_canvas(canvas, a_ring, ax0, ay_b)
            stem_x = ax0 + a_ring.shape[1] - max(2.0, tw * 0.34)
            _draw_textured_stem(
                canvas, shaft, stem_x,
                ay_b - a_ring.shape[0], ay_b,
                max(4.0, tw * 1.02), tw * 0.8,
            )
            # Внешнее незамкнутое кольцо
            steps = 120
            start_ang = 0.60
            end_ang = 2.0 * np.pi - 0.14
            for i in range(steps + 1):
                ang = start_ang + (end_ang - start_ang) * (i / float(steps))
                px = cx + r_out * np.cos(ang)
                py = ac_y + r_out * np.sin(ang)
                cv2.ellipse(
                    canvas,
                    (int(round(px)), int(round(py))),
                    (max(2, int(round(tw * 0.48))), max(2, int(round(tw * 0.44)))),
                    0, 0, 360, 255, -1,
                )
            # Перемычка справа между стволом 'a' и внешней спиралью
            _stroke_broad_nib_bezier(
                canvas,
                (stem_x, ay_b - tw * 0.35),
                (stem_x + sw * 0.24, ay_b + tw * 0.62),
                (cx + r_out * 0.86, ay_b + tw * 0.35),
                (cx + r_out * np.cos(-0.14), ac_y + r_out * np.sin(-0.14)),
                rx=max(2.0, tw * 0.46), ry=max(2.0, tw * 0.42),
            )

        elif ch == "&":
            # Классический антиквенный амперсанд (две петли и плавный правый хвост)
            top_y = cap_top - cap_h * 0.01
            mid_amp = cap_top + cap_h * 0.44
            lx = cx - cap_h * 0.34
            rx = cx + cap_h * 0.34
            # Верхняя петля
            _stroke_broad_nib_bezier(
                canvas,
                (cx - cap_h * 0.02, mid_amp),
                (cx + cap_h * 0.14, top_y + cap_h * 0.16),
                (cx + cap_h * 0.02, top_y),
                (cx - cap_h * 0.12, top_y + tw * 0.3),
                rx=sw * 0.38, ry=tw * 0.40,
            )
            _stroke_broad_nib_bezier(
                canvas,
                (cx - cap_h * 0.12, top_y + tw * 0.3),
                (cx - cap_h * 0.26, top_y + cap_h * 0.06),
                (cx - cap_h * 0.24, mid_amp - cap_h * 0.06),
                (rx - cap_h * 0.02, baseline - tw * 0.35),
                rx=sw * 0.48, ry=tw * 0.42,
            )
            # Нижнее пузо и выход к правому верхнему плечу
            _stroke_broad_nib_bezier(
                canvas,
                (cx - cap_h * 0.02, mid_amp),
                (lx - sw * 0.10, mid_amp + cap_h * 0.16),
                (lx - sw * 0.08, baseline + cap_h * 0.02),
                (cx - cap_h * 0.02, baseline + cap_h * 0.01),
                rx=sw * 0.48, ry=tw * 0.44,
            )
            _stroke_broad_nib_bezier(
                canvas,
                (cx - cap_h * 0.02, baseline + cap_h * 0.01),
                (cx + cap_h * 0.16, baseline + cap_h * 0.01),
                (rx - cap_h * 0.05, mid_amp + cap_h * 0.14),
                (rx + cap_h * 0.00, mid_amp + cap_h * 0.02),
                rx=sw * 0.36, ry=tw * 0.40, taper_end=0.80,
            )
            _draw_serif_rect(canvas, rx - cap_h * 0.06, rx + cap_h * 0.07, mid_amp - tw * 0.22, mid_amp + tw * 0.48)
            _draw_serif_rect(canvas, rx - cap_h * 0.10, rx + cap_h * 0.05, baseline - tw * 0.68, baseline)

        elif ch == "№":
            # Донорская сборка N (или H-независимый каркас из стволов) + надстрочное o + подчёркивание
            n_h = cap_h
            n_w = cap_h * 0.56
            tot_w = cap_h * 0.96
            n_x0 = cx - tot_w * 0.5
            n_src = caps.get("N")
            if n_src is not None:
                nc = extract_crop(n_src, cap_top, baseline)
                nw_s = max(16, int(round(nc.shape[1] * (n_h / float(max(1, nc.shape[0]))) * 0.80)))
                np_img = resize_and_compensate(nc, nw_s, n_h, stem_w, 0.90)
                place_on_canvas(canvas, np_img, n_x0, baseline)
                right_start = n_x0 + np_img.shape[1] + max(6.0, sw * 0.42)
            else:
                sw_n = max(5.0, sw * 0.76)
                l_cx = n_x0 + sw_n * 0.65
                r_cx = n_x0 + n_w - sw_n * 0.65
                _draw_textured_stem(canvas, shaft, l_cx, cap_top, baseline, sw_n, tw, top_left_serif=0.36, bot_left_serif=0.36, bot_right_serif=0.32)
                _draw_textured_stem(canvas, shaft, r_cx, cap_top, baseline, sw_n, tw, top_left_serif=0.30, top_right_serif=0.36)
                _draw_textured_diag_bar(canvas, (l_cx, cap_top + tw * 0.6), (r_cx, baseline - tw * 0.6), max(4.0, sw_n * 0.86))
                right_start = n_x0 + n_w + max(6.0, sw * 0.42)

            o_h = cap_h * 0.36
            o_w = cap_h * 0.31
            ring = _make_donor_ring(caps, metrics, o_w, o_h, stem_ratio=0.78)
            place_on_canvas(canvas, ring, right_start, cap_top, align_bottom=False)
            bar_w = max(ring.shape[1] * 0.98, o_w * 0.98)
            bar_h = max(3.0, tw * 0.90)
            bar = _make_donor_bar(prims, bar_w, bar_h, stem_w)
            place_on_canvas(canvas, bar, right_start + (ring.shape[1] - bar.shape[1]) * 0.5, cap_top + o_h + max(6.0, tw * 1.45), align_bottom=False)

        elif ch == "§":
            y1 = cap_top
            y2 = baseline + desc_h * 0.16
            h_tot = y2 - y1
            sw_s = sw * 0.76
            _build_donor_s_curve(canvas, cx, y1, y1 + h_tot * 0.64, cap_h * 0.48, sw_s, tw * 0.90)
            _build_donor_s_curve(canvas, cx, y1 + h_tot * 0.36, y2, cap_h * 0.48, sw_s, tw * 0.90)

        elif ch == "<":
            ch_h = x_height * 0.64
            dx = ch_h * 0.52
            thick = max(3.0, tw * 1.06)
            _draw_textured_diag_bar(canvas, (cx + dx * 0.5, mid_y - ch_h * 0.5), (cx - dx * 0.5, mid_y), thick)
            _draw_textured_diag_bar(canvas, (cx - dx * 0.5, mid_y), (cx + dx * 0.5, mid_y + ch_h * 0.5), thick)

        elif ch == ">":
            ch_h = x_height * 0.64
            dx = ch_h * 0.52
            thick = max(3.0, tw * 1.06)
            _draw_textured_diag_bar(canvas, (cx - dx * 0.5, mid_y - ch_h * 0.5), (cx + dx * 0.5, mid_y), thick)
            _draw_textured_diag_bar(canvas, (cx + dx * 0.5, mid_y), (cx - dx * 0.5, mid_y + ch_h * 0.5), thick)

        elif ch == "~":
            w_t = cap_h * 0.56
            amp = x_height * 0.16
            lx = cx - w_t * 0.5
            rx = cx + w_t * 0.5
            _stroke_broad_nib_bezier(
                canvas,
                (lx, mid_y + amp * 0.45),
                (lx + w_t * 0.28, mid_y - amp * 1.55),
                (rx - w_t * 0.28, mid_y + amp * 1.55),
                (rx, mid_y - amp * 0.45),
                rx=max(2.0, tw * 0.54), ry=max(2.0, tw * 0.48),
            )

        elif ch == "^":
            top_y = cap_top + cap_h * 0.04
            ch_h = cap_h * 0.34
            dx = cap_h * 0.22
            thick = max(3.0, tw * 1.02)
            _draw_textured_diag_bar(canvas, (cx - dx, top_y + ch_h), (cx, top_y), thick)
            _draw_textured_diag_bar(canvas, (cx, top_y), (cx + dx, top_y + ch_h), thick)

        out[ch] = finalize_glyph(canvas, work_size, out_size, blur_radius, smooth)

    return out


def _find_preview_font(size: int = 16):
    try:
        from PIL import ImageFont
    except ImportError:
        return None
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ]
    for p in candidates:
        if os.path.isfile(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                continue
    return None


def save_preview_sheet(
    glyphs: Dict[str, np.ndarray],
    chars: Sequence[str],
    out_path: str,
    title: str,
    metrics_orig: Dict[str, float],
    work_size: int,
    show_cap_line: bool = False,
) -> None:
    """Собирает сетку превью с Unicode-подписями (поддержка кириллицы через Pillow)."""
    if not glyphs:
        return
    cols = 11 if len(chars) > 26 else 10
    rows = (len(chars) + cols - 1) // cols
    cell_w, cell_h = 136, 168
    header_h = 46
    pad_box = 10
    g_box = cell_w - pad_box * 2

    # Относительные направляющие (cap_top, x_top, baseline, desc_bot) для визуальной проверки выравнивания
    rel_cap_top = metrics_orig["cap_top"] / float(work_size)
    rel_x_top = metrics_orig["x_top"] / float(work_size)
    rel_base = metrics_orig["baseline"] / float(work_size)
    rel_desc = metrics_orig["desc_bot"] / float(work_size)

    try:
        from PIL import Image, ImageDraw

        sheet = Image.new("RGB", (cols * cell_w + 16, rows * cell_h + header_h + 16), (34, 32, 30))
        draw = ImageDraw.Draw(sheet)
        f_title = _find_preview_font(18)
        f_lbl = _find_preview_font(13)
        draw.text((14, 14), title, fill=(242, 238, 228), font=f_title)

        for idx, ch in enumerate(chars):
            if ch not in glyphs:
                continue
            r, c = divmod(idx, cols)
            x0 = 8 + c * cell_w + pad_box
            y0 = header_h + r * cell_h + 8
            g_arr = cv2.resize(glyphs[ch], (g_box, g_box), interpolation=cv2.INTER_AREA)
            g_rgb = Image.fromarray(cv2.cvtColor(g_arr, cv2.COLOR_GRAY2RGB))
            # Лёгкие линии метрик (cap-height, x-height, baseline, descender)
            gd = ImageDraw.Draw(g_rgb)
            if show_cap_line:
                gd.line([(0, int(g_box * rel_cap_top)), (g_box, int(g_box * rel_cap_top))], fill=(185, 220, 190), width=1)
            gd.line([(0, int(g_box * rel_x_top)), (g_box, int(g_box * rel_x_top))], fill=(210, 225, 245), width=1)
            gd.line([(0, int(g_box * rel_base)), (g_box, int(g_box * rel_base))], fill=(235, 195, 195), width=1)
            gd.line([(0, int(g_box * rel_desc)), (g_box, int(g_box * rel_desc))], fill=(220, 220, 220), width=1)
            sheet.paste(g_rgb, (x0, y0))
            label = f"U+{ord(ch):04X} ({ch})"
            draw.text((x0 + 4, y0 + g_box + 8), label, fill=(225, 220, 212), font=f_lbl)

        os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
        sheet.save(out_path)
    except Exception:
        # Запасной рендер через OpenCV (ASCII-подписи)
        sheet = np.full((rows * cell_h + header_h, cols * cell_w, 3), 38, dtype=np.uint8)
        for idx, ch in enumerate(chars):
            if ch not in glyphs:
                continue
            r, c = divmod(idx, cols)
            x0 = c * cell_w + pad_box
            y0 = header_h + r * cell_h + 8
            g = cv2.resize(glyphs[ch], (g_box, g_box), interpolation=cv2.INTER_AREA)
            sheet[y0:y0 + g_box, x0:x0 + g_box] = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
            cv2.putText(sheet, f"U+{ord(ch):04X}", (x0 + 10, y0 + g_box + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)
        write_image_unicode(out_path, sheet)


def build_lowercase(
    input_dir: str,
    output_dir: str,
    script_mode: str = "auto",
    symbols_mode: str = "all",
    overwrite_existing: bool = False,
    style: str = "classic",
    x_ratio: float = 0.70,
    w_scale: float = 0.74,
    work_size: int = 512,
    out_size: int = 0,
    copy_caps: bool = False,
    smooth: bool = False,
) -> Dict[str, int]:
    png_dir = resolve_input_png_dir(input_dir)
    if not os.path.isdir(png_dir):
        raise SystemExit(f"[ошибка] Входная папка не найдена: {png_dir}")

    work_size = max(256, int(work_size))
    caps, orig_sz = load_caps(png_dir, work_size=work_size)
    if not caps:
        raise SystemExit(
            f"[ошибка] В папке не найдены заглавные глифы U+XXXX.png (U+0041..U+005A или U+0410..U+042F/U+0401): {png_dir}"
        )

    eff_out_size = int(out_size) if out_size and out_size > 0 else max(64, max(orig_sz))
    scripts = detect_target_scripts(script_mode, caps)
    metrics = measure_metrics(caps, work_size=work_size, x_ratio=x_ratio)
    metrics["w_scale"] = max(0.55, min(1.00, float(w_scale)))
    blur_radius = max(1, int(round(work_size / 190.0)))  # ~2-3px на 512px -> не плавит засечки!

    print(
        f"Вход: {png_dir} | Найдено заглавных: {len(caps)} | Буквы: {', '.join(scripts) or 'нет'} | "
        f"Символы: {symbols_mode} | Стиль: {style} | CapHeight={int(metrics['cap_h'])}, x-height={int(metrics['x_height'])}, "
        f"w_scale={metrics['w_scale']:.2f}, StemWidth={metrics['stem_w']:.1f}px (work={work_size}, out={eff_out_size})"
    )

    prims = _build_primitives(caps, metrics)
    os.makedirs(output_dir, exist_ok=True)
    # Если выход — корень проекта (есть svg/ или manifest.json), сохраняем в output_dir/png
    out_png_dir = (
        os.path.join(output_dir, "png")
        if (os.path.isfile(os.path.join(output_dir, "manifest.json")) or os.path.isdir(os.path.join(output_dir, "svg")))
        else output_dir
    )
    os.makedirs(out_png_dir, exist_ok=True)

    counts: Dict[str, int] = {}
    skipped_originals: List[str] = []

    if "latin" in scripts:
        lat_out = generate_latin_lowercase(caps, prims, metrics, work_size, eff_out_size, blur_radius, smooth)
        for ch, img in lat_out.items():
            write_image_unicode(os.path.join(out_png_dir, f"U+{ord(ch):04X}.png"), img)
        save_preview_sheet(
            lat_out,
            LATIN_LOWER,
            os.path.join(output_dir, "lowercase_latin_preview.png"),
            f"Latin lowercase (kitbash, x-ratio={x_ratio:.2f}, w-scale={metrics['w_scale']:.2f}, {len(lat_out)}/26)",
            metrics,
            work_size,
        )
        counts["latin"] = len(lat_out)

    if "cyrillic" in scripts:
        cyr_out = generate_cyrillic_lowercase(caps, prims, metrics, work_size, eff_out_size, blur_radius, smooth, style=style)
        for ch, img in cyr_out.items():
            write_image_unicode(os.path.join(out_png_dir, f"U+{ord(ch):04X}.png"), img)
        save_preview_sheet(
            cyr_out,
            CYR_LOWER,
            os.path.join(output_dir, "lowercase_cyrillic_preview.png"),
            f"Cyrillic lowercase (kitbash {style}, x-ratio={x_ratio:.2f}, w-scale={metrics['w_scale']:.2f}, {len(cyr_out)}/33)",
            metrics,
            work_size,
        )
        counts["cyrillic"] = len(cyr_out)

    if symbols_mode in ("all", "digits"):
        dig_raw = generate_digits(caps, prims, metrics, work_size, eff_out_size, blur_radius, smooth)
        dig_written: Dict[str, np.ndarray] = {}
        for ch, img in dig_raw.items():
            if not overwrite_existing and find_glyph_png(png_dir, ch):
                skipped_originals.append(ch)
                continue
            write_image_unicode(os.path.join(out_png_dir, f"U+{ord(ch):04X}.png"), img)
            dig_written[ch] = img
        if dig_raw:
            save_preview_sheet(
                dig_raw,
                DIGITS,
                os.path.join(output_dir, "digits_preview.png"),
                f"Digits (kitbash lining figures, {len(dig_raw)}/{len(DIGITS)})",
                metrics,
                work_size,
                show_cap_line=True,
            )
        counts["digits"] = len(dig_written)

    if symbols_mode in ("all", "punct"):
        pun_raw = generate_punctuation(caps, prims, metrics, work_size, eff_out_size, blur_radius, smooth)
        pun_written: Dict[str, np.ndarray] = {}
        for ch, img in pun_raw.items():
            if not overwrite_existing and find_glyph_png(png_dir, ch):
                skipped_originals.append(ch)
                continue
            write_image_unicode(os.path.join(out_png_dir, f"U+{ord(ch):04X}.png"), img)
            pun_written[ch] = img
        if pun_raw:
            save_preview_sheet(
                pun_raw,
                PUNCT_CHARS,
                os.path.join(output_dir, "punctuation_preview.png"),
                f"Punctuation & symbols (kitbash, {len(pun_raw)}/{len(PUNCT_CHARS)})",
                metrics,
                work_size,
                show_cap_line=True,
            )
        counts["punct"] = len(pun_written)

    if copy_caps:
        copied = 0
        for ch in LATIN_UPPER + CYR_UPPER:
            src_p = find_glyph_png(png_dir, ch)
            if src_p:
                dst_p = os.path.join(out_png_dir, f"U+{ord(ch):04X}.png")
                if os.path.abspath(src_p) != os.path.abspath(dst_p):
                    raw = np.fromfile(src_p, dtype=np.uint8)
                    raw.tofile(dst_p)
                    copied += 1
        counts["copied_caps"] = copied

    if skipped_originals:
        print(f"Сохранены исходные (не перезаписаны, {len(skipped_originals)}): {' '.join(skipped_originals)}")

    total = counts.get("latin", 0) + counts.get("cyrillic", 0) + counts.get("digits", 0) + counts.get("punct", 0)
    print(f"Готово! Сгенерировано глифов: {total} ({counts}) -> {out_png_dir}")
    return counts


def build_arg_parser() -> argparse.ArgumentParser:
    h = _HELP_TEXT[_detect_cli_lang()]
    p = argparse.ArgumentParser(
        description=h["desc"],
        epilog=h["epilog"],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("-i", "--input", required=True, help=h["input"])
    p.add_argument("-o", "--output", default="./lowercase_out", help=h["output"])
    p.add_argument("--script", choices=["auto", "latin", "cyrillic", "both", "none"], default="auto", help=h["script"])
    p.add_argument("--symbols", choices=["all", "digits", "punct", "none"], default="all", help=h["symbols"])
    p.add_argument("--overwrite", action="store_true", help=h["overwrite"])
    p.add_argument("--style", choices=["classic", "smallcaps"], default="classic", help=h["style"])
    p.add_argument("--x-ratio", type=float, default=0.70, help=h["x_ratio"])
    p.add_argument("--w-scale", type=float, default=0.74, help=h["w_scale"])
    p.add_argument("--work-size", type=int, default=512, help=h["work_size"])
    p.add_argument("--out-size", type=int, default=0, help=h["out_size"])
    p.add_argument("--copy-caps", action="store_true", help=h["copy_caps"])
    p.add_argument("--smooth", action="store_true", help=h["smooth"])
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    build_lowercase(
        input_dir=args.input,
        output_dir=args.output,
        script_mode=args.script,
        symbols_mode=args.symbols,
        overwrite_existing=args.overwrite,
        style=args.style,
        x_ratio=args.x_ratio,
        w_scale=args.w_scale,
        work_size=args.work_size,
        out_size=args.out_size,
        copy_caps=args.copy_caps,
        smooth=args.smooth,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
