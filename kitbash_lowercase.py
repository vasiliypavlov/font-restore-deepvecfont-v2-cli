import os
import sys
import argparse
import cv2
import numpy as np


def load_glyph_mask(path):
    """Загружает PNG и возвращает бинарную маску (255 = чернила, 0 = фон)."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    if np.mean(img) > 127:
        img = 255 - img
    _, mask = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
    return mask


def get_bbox(mask):
    """Возвращает (x1, y1, x2, y2) ненулевых пикселей."""
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return 0, 0, mask.shape[1], mask.shape[0]
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def extract_crop(mask, top_y, bot_y):
    """Вырезает глиф по вертикальным границам и обрезает пустые поля по X."""
    x1, y1, x2, y2 = get_bbox(mask)
    return mask[top_y:bot_y, x1:x2]


def resize_and_compensate(part, target_w, target_h, orig_stem, target_stem_ratio=0.92):
    """Масштабирует деталь и компенсирует потерю толщины штриха."""
    if part.size == 0 or target_w <= 0 or target_h <= 0:
        return np.zeros((max(1, target_h), max(1, target_w)), dtype=np.uint8)

    h, w = part.shape
    scale_x = target_w / float(w)
    scale_y = target_h / float(h)

    pad = int(orig_stem * 0.6) + 10
    resized = cv2.resize(part, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
    padded = cv2.copyMakeBorder(resized, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)

    avg_scale = (scale_x + scale_y) / 2.0
    new_stem = orig_stem * avg_scale
    desired_stem = orig_stem * target_stem_ratio
    diff = desired_stem - new_stem

    if diff > 1.0:
        k_size = int(round(diff))
        if k_size % 2 == 0:
            k_size += 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
        padded = cv2.dilate(padded, kernel, iterations=1)

    _, padded = cv2.threshold(padded, 127, 255, cv2.THRESH_BINARY)
    x1, y1, x2, y2 = get_bbox(padded)
    return padded[y1:y2, x1:x2]


def place_on_canvas(canvas, part, x, y, align_bottom=True):
    """Накладывает деталь на холст (по умолчанию выравнивание по нижней точке Y)."""
    ph, pw = part.shape
    ch, cw = canvas.shape
    top = (y - ph) if align_bottom else y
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


def fuse_ink(canvas, blur_radius=2):
    """Сплавляет стыки деталей с сохранением мягкой фактуры ручной печати."""
    k = blur_radius * 2 + 1
    blurred = cv2.GaussianBlur(canvas, (k, k), 0)
    _, fused = cv2.threshold(blurred, 120, 255, cv2.THRESH_BINARY)
    return fused


def measure_stem_width(mask_I, top_y, bot_y):
    """Замеряет толщину основного вертикального штриха по центру буквы I."""
    mid_y = (top_y + bot_y) // 2
    row = mask_I[mid_y - 5:mid_y + 5, :]
    widths = [np.sum(r > 0) for r in row if np.sum(r > 0) > 0]
    return float(np.median(widths)) if widths else 20.0


def build_lowercase(input_dir, output_dir, x_ratio=0.70):
    os.makedirs(output_dir, exist_ok=True)

    # Загружаем заглавные U+0041.png ... U+005A.png
    caps = {}
    for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        hex_code = f"{ord(ch):04X}"
        p = os.path.join(input_dir, f"U+{hex_code}.png")
        m = load_glyph_mask(p)
        if m is not None:
            caps[ch] = m

    if "H" not in caps or "O" not in caps:
        print("Ошибка: в папке должны быть как минимум U+0048.png (H) и U+004F.png (O)")
        sys.exit(1)

    H_img, W_img = caps["H"].shape
    _, cap_top, _, baseline = get_bbox(caps["H"])
    cap_h = baseline - cap_top
    x_height = int(round(cap_h * x_ratio))
    x_top = baseline - x_height
    asc_top = int(round(cap_top - cap_h * 0.04))
    desc_bot = int(round(baseline + cap_h * 0.28))

    ref_I = caps.get("I", caps["H"])
    stem_w = measure_stem_width(ref_I, cap_top, baseline)
    print(f"Метрики: CapHeight={cap_h}px, x-height={x_height}px, StemWidth={stem_w:.1f}px")

    def get_scaled(ch, w_scale, h_target, stem_ratio=0.92):
        src = extract_crop(caps[ch], cap_top, baseline)
        tw = int(round(src.shape[1] * w_scale))
        return resize_and_compensate(src, tw, h_target, stem_w, stem_ratio)

    # Базовые компоненты
    stem_short = get_scaled("I", 0.90, x_height, 0.93)
    stem_tall = get_scaled("I", 0.92, baseline - asc_top, 0.95)
    bowl_o = get_scaled("O", 0.84, x_height, 0.92)
    arch_u = cv2.rotate(get_scaled("U", 0.86, x_height, 0.92), cv2.ROTATE_180)
    hook_j = cv2.rotate(get_scaled("J", 0.85, x_height + int(cap_h * 0.25), 0.92), cv2.ROTATE_180)

    # Точка для i, j из нижней капли J
    j_crop = extract_crop(caps["J"], cap_top, baseline)
    dot_part = j_crop[int(j_crop.shape[0] * 0.65):, :int(j_crop.shape[1] * 0.45)]
    dot = resize_and_compensate(dot_part, int(stem_w * 1.15), int(stem_w * 1.15), stem_w, 0.95)

    # Перекладина из H
    h_crop = extract_crop(caps["H"], cap_top, baseline)
    bar_h = h_crop[int(cap_h * 0.42):int(cap_h * 0.58), :]
    crossbar = resize_and_compensate(bar_h, int(bowl_o.shape[1] * 0.72), int(stem_w * 0.75), stem_w, 0.85)

    generated = {}

    for ch in "abcdefghijklmnopqrstuvwxyz":
        canvas = np.zeros((H_img, W_img), dtype=np.uint8)
        cx = W_img // 2

        if ch in "cosvwxz":
            part = get_scaled(ch.upper(), 0.84, x_height, 0.92)
            place_on_canvas(canvas, part, cx - part.shape[1] // 2, baseline)

        elif ch == "u":
            part = get_scaled("U", 0.86, x_height, 0.92)
            place_on_canvas(canvas, part, cx - part.shape[1] // 2, baseline)

        elif ch == "i":
            place_on_canvas(canvas, stem_short, cx - stem_short.shape[1] // 2, baseline)
            place_on_canvas(canvas, dot, cx - dot.shape[1] // 2, x_top - int(stem_w * 0.45))

        elif ch == "l":
            place_on_canvas(canvas, stem_tall, cx - stem_tall.shape[1] // 2, baseline)

        elif ch == "n":
            w_tot = arch_u.shape[1]
            place_on_canvas(canvas, arch_u, cx - w_tot // 2, baseline)
            place_on_canvas(canvas, stem_short, cx - w_tot // 2, baseline)

        elif ch == "h":
            w_tot = arch_u.shape[1]
            place_on_canvas(canvas, arch_u, cx - w_tot // 2, baseline)
            place_on_canvas(canvas, stem_tall, cx - w_tot // 2, baseline)

        elif ch == "m":
            arch_narrow = cv2.resize(arch_u, (int(arch_u.shape[1] * 0.78), arch_u.shape[0]))
            step = arch_narrow.shape[1] - int(stem_w * 0.75)
            w_tot = arch_narrow.shape[1] + step
            x0 = cx - w_tot // 2
            place_on_canvas(canvas, stem_short, x0, baseline)
            place_on_canvas(canvas, arch_narrow, x0, baseline)
            place_on_canvas(canvas, arch_narrow, x0 + step, baseline)

        elif ch == "r":
            r_arch = arch_u[:, :int(arch_u.shape[1] * 0.75)]
            w_tot = r_arch.shape[1]
            place_on_canvas(canvas, stem_short, cx - w_tot // 2, baseline)
            place_on_canvas(canvas, r_arch, cx - w_tot // 2, baseline)

        elif ch == "b":
            w_tot = bowl_o.shape[1] + int(stem_w * 0.25)
            x0 = cx - w_tot // 2
            place_on_canvas(canvas, stem_tall, x0, baseline)
            place_on_canvas(canvas, bowl_o, x0 + int(stem_w * 0.25), baseline)

        elif ch == "d":
            w_tot = bowl_o.shape[1] + int(stem_w * 0.25)
            x0 = cx - w_tot // 2
            place_on_canvas(canvas, bowl_o, x0, baseline)
            place_on_canvas(canvas, stem_tall, x0 + w_tot - stem_tall.shape[1], baseline)

        elif ch == "p":
            w_tot = bowl_o.shape[1] + int(stem_w * 0.25)
            x0 = cx - w_tot // 2
            place_on_canvas(canvas, stem_tall, x0, desc_bot)
            place_on_canvas(canvas, bowl_o, x0 + int(stem_w * 0.25), baseline)

        elif ch == "q":
            w_tot = bowl_o.shape[1] + int(stem_w * 0.25)
            x0 = cx - w_tot // 2
            place_on_canvas(canvas, bowl_o, x0, baseline)
            place_on_canvas(canvas, stem_tall, x0 + w_tot - stem_tall.shape[1], desc_bot)

        elif ch == "a":
            w_tot = bowl_o.shape[1] + int(stem_w * 0.25)
            x0 = cx - w_tot // 2
            place_on_canvas(canvas, bowl_o, x0, baseline)
            place_on_canvas(canvas, stem_short, x0 + w_tot - stem_short.shape[1], baseline)

        elif ch == "e":
            c_part = get_scaled("C", 0.84, x_height, 0.92)
            x0 = cx - c_part.shape[1] // 2
            place_on_canvas(canvas, c_part, x0, baseline)
            place_on_canvas(canvas, crossbar, x0 + int(stem_w * 0.35), baseline - int(x_height * 0.44))

        elif ch == "f":
            place_on_canvas(canvas, hook_j, cx - hook_j.shape[1] // 2, baseline)
            place_on_canvas(canvas, crossbar, cx - crossbar.shape[1] // 2, x_top + int(stem_w * 0.8))

        elif ch == "t":
            t_stem = cv2.rotate(hook_j, cv2.ROTATE_180)
            t_stem = t_stem[int(t_stem.shape[0] * 0.15):, :]
            place_on_canvas(canvas, t_stem, cx - t_stem.shape[1] // 2, baseline)
            place_on_canvas(canvas, crossbar, cx - crossbar.shape[1] // 2, x_top + int(stem_w * 0.8))

        elif ch == "g":
            g_bowl = resize_and_compensate(bowl_o, bowl_o.shape[1], int(x_height * 0.85), stem_w, 0.92)
            j_tail = get_scaled("J", 0.85, int(x_height * 0.95), 0.92)
            place_on_canvas(canvas, g_bowl, cx - g_bowl.shape[1] // 2, baseline - int(x_height * 0.15))
            place_on_canvas(canvas, j_tail, cx - j_tail.shape[1] // 2, desc_bot)

        elif ch == "j":
            j_body = get_scaled("J", 0.85, desc_bot - x_top, 0.92)
            place_on_canvas(canvas, j_body, cx - j_body.shape[1] // 2, desc_bot)
            place_on_canvas(canvas, dot, cx - dot.shape[1] // 2 + int(stem_w * 0.3), x_top - int(stem_w * 0.45))

        elif ch == "k":
            k_full = extract_crop(caps["K"], cap_top, baseline)
            k_arms = k_full[:, int(stem_w * 0.7):]
            k_arms_scaled = resize_and_compensate(k_arms, int(k_arms.shape[1] * 0.82), x_height, stem_w, 0.90)
            w_tot = stem_tall.shape[1] + k_arms_scaled.shape[1] - int(stem_w * 0.3)
            x0 = cx - w_tot // 2
            place_on_canvas(canvas, stem_tall, x0, baseline)
            place_on_canvas(canvas, k_arms_scaled, x0 + stem_tall.shape[1] - int(stem_w * 0.3), baseline)

        elif ch == "y":
            y_part = get_scaled("Y", 0.85, desc_bot - x_top, 0.92)
            place_on_canvas(canvas, y_part, cx - y_part.shape[1] // 2, desc_bot)

        fused = fuse_ink(canvas, blur_radius=2)
        out_img = 255 - fused
        generated[ch] = out_img

        out_hex = f"{ord(ch):04X}"
        out_path = os.path.join(output_dir, f"U+{out_hex}.png")
        cv2.imwrite(out_path, out_img)

    save_preview_sheet(generated, os.path.join(output_dir, "lowercase_preview.png"))
    print(f"Готово! Сгенерировано 26 строчных глифов (U+0061..U+007A) в папке: {output_dir}")


def save_preview_sheet(glyphs, out_path):
    """Собирает сетку 10x3 для быстрого визуального контроля."""
    chars = "abcdefghijklmnopqrstuvwxyz"
    cell_h, cell_w = 160, 140
    cols = 10
    rows = 3
    sheet = np.full((rows * cell_h, cols * cell_w, 3), 40, dtype=np.uint8)

    for idx, ch in enumerate(chars):
        r, c = divmod(idx, cols)
        y0, x0 = r * cell_h + 10, c * cell_w + 10
        g = cv2.resize(glyphs[ch], (cell_w - 20, cell_h - 35), interpolation=cv2.INTER_AREA)
        g_bgr = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        sheet[y0:y0 + g.shape[0], x0:x0 + g.shape[1]] = g_bgr
        label = f"U+{ord(ch):04X} ({ch})"
        cv2.putText(sheet, label, (x0 + 12, y0 + cell_h - 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1, cv2.LINE_AA)

    cv2.imwrite(out_path, sheet)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Генератор строчных букв из U+0041..U+005A.")
    parser.add_argument("-i", "--input", required=True, help="Папка с U+0041.png ... U+005A.png")
    parser.add_argument("-o", "--output", default="./lowercase_out", help="Папка для сохранения U+0061.png ... U+007A.png")
    parser.add_argument("--x-ratio", type=float, default=0.70, help="Отношение x-height к высоте заглавных (по умолчанию 0.70)")
    args = parser.parse_args()

    build_lowercase(args.input, args.output, args.x_ratio)
