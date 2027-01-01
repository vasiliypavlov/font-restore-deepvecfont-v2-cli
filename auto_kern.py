import sys
import argparse
import numpy as np
from fontTools.ttLib import TTFont, newTable
from fontTools.pens.recordingPen import RecordingPen
from fontTools.feaLib.builder import addOpenTypeFeaturesFromString

def eval_quad(p0, p1, p2, t):
    u = 1.0 - t
    return (u * u) * p0 + 2 * u * t * p1 + (t * t) * p2

def eval_cubic(p0, p1, p2, p3, t):
    u = 1.0 - t
    return (u**3) * p0 + 3 * (u**2) * t * p1 + 3 * u * (t**2) * p2 + (t**3) * p3

def get_glyph_segments(glyph_set, glyph_name, curve_steps=12):
    """Извлекает контур глифа и разбивает кривые Безье на отрезки без сторонних pen-модулей."""
    rec_pen = RecordingPen()
    glyph_set[glyph_name].draw(rec_pen)

    segments = []
    curr_pt = None
    start_pt = None
    ts = np.linspace(0.0, 1.0, curve_steps + 1)

    for op, args in rec_pen.value:
        if op == "moveTo":
            curr_pt = np.array(args[0], dtype=float)
            start_pt = curr_pt
        elif op == "lineTo":
            next_pt = np.array(args[0], dtype=float)
            segments.append((curr_pt, next_pt))
            curr_pt = next_pt
        elif op == "qCurveTo":
            pts = [curr_pt] + [np.array(p, dtype=float) for p in args]
            # Обработка TrueType implied on-curve points
            if len(pts) == 3:
                p0, p1, p2 = pts
                curve_pts = [eval_quad(p0, p1, p2, t) for t in ts]
                for i in range(len(curve_pts) - 1):
                    segments.append((curve_pts[i], curve_pts[i + 1]))
            else:
                for i in range(1, len(pts) - 1):
                    p0 = pts[i - 1] if i == 1 else 0.5 * (pts[i - 1] + pts[i])
                    p1 = pts[i]
                    p2 = pts[-1] if i == len(pts) - 2 else 0.5 * (pts[i] + pts[i + 1])
                    curve_pts = [eval_quad(p0, p1, p2, t) for t in ts]
                    for j in range(len(curve_pts) - 1):
                        segments.append((curve_pts[j], curve_pts[j + 1]))
            curr_pt = pts[-1]
        elif op == "curveTo":
            p0 = curr_pt
            p1, p2, p3 = [np.array(p, dtype=float) for p in args]
            curve_pts = [eval_cubic(p0, p1, p2, p3, t) for t in ts]
            for i in range(len(curve_pts) - 1):
                segments.append((curve_pts[i], curve_pts[i + 1]))
            curr_pt = p3
        elif op == "closePath":
            if curr_pt is not None and start_pt is not None and not np.allclose(curr_pt, start_pt):
                segments.append((curr_pt, start_pt))
            curr_pt = None

    return segments

def compute_profiles(segments, y_min, y_max, steps=80):
    """Вычисляет левый и правый контурные профили по горизонтальным срезам."""
    ys = np.linspace(y_min, y_max, steps)
    left_prof = np.full(steps, np.inf)
    right_prof = np.full(steps, -np.inf)

    for (x1, y1), (x2, y2) in segments:
        if y1 == y2:
            continue
        ymin_seg, ymax_seg = (y1, y2) if y1 < y2 else (y2, y1)
        idx = np.where((ys >= ymin_seg) & (ys <= ymax_seg))[0]
        if len(idx) > 0:
            t = (ys[idx] - y1) / (y2 - y1)
            xs = x1 + t * (x2 - x1)
            left_prof[idx] = np.minimum(left_prof[idx], xs)
            right_prof[idx] = np.maximum(right_prof[idx], xs)

    return left_prof, right_prof

def calc_pair_kern(prof_L, prof_R, advance_L, target_gap, min_allowed_gap, max_kern):
    """Рассчитывает сдвиг кернинга на основе сближения контурных профилей."""
    _, right_L = prof_L
    left_R, _ = prof_R

    valid = np.isfinite(right_L) & np.isfinite(left_R)
    if not np.any(valid):
        return 0

    gaps = (advance_L + left_R[valid]) - right_L[valid]
    min_gap = float(np.min(gaps))
    optical_gap = float(np.percentile(gaps, 15))

    shift = target_gap - optical_gap
    if min_gap + shift < min_allowed_gap:
        shift = min_allowed_gap - min_gap

    kern_val = int(round(shift))
    kern_val = max(-max_kern, min(max_kern // 2, kern_val))
    return kern_val if abs(kern_val) >= 8 else 0

def generate_candidate_pairs():
    """Формирует список критических пар для кириллицы и латиницы."""
    cyr_upper = "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"
    cyr_lower = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
    lat_upper = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    lat_lower = "abcdefghijklmnopqrstuvwxyz"
    punct = ".,-:;!?»«"

    pairs = set()
    for u in cyr_upper:
        for l in cyr_lower:
            pairs.add((u, l))
    for u in lat_upper:
        for l in lat_lower:
            pairs.add((u, l))

    for u1 in cyr_upper:
        for u2 in cyr_upper:
            pairs.add((u1, u2))
    for u1 in lat_upper:
        for u2 in lat_upper:
            pairs.add((u1, u2))

    for l1 in "авгдеопрстуфх":
        for l2 in cyr_lower:
            pairs.add((l1, l2))
    for l1 in "acdefgkoprsvwxy":
        for l2 in lat_lower:
            pairs.add((l1, l2))

    for ch in cyr_upper + cyr_lower + lat_upper + lat_lower:
        for p in punct:
            pairs.add((ch, p))
            pairs.add((p, ch))

    return sorted(pairs)

def write_kern_and_gpos(font, kerning_dict):
    """Записывает кернинг в классическую таблицу 'kern' и современную 'GPOS' через feaLib."""
    if not kerning_dict:
        return

    # 1. Классическая таблица 'kern' (формат 0)
    kern_table = newTable("kern")
    kern_table.version = 0
    subtable = kern_table.getSubtable(0) if hasattr(kern_table, "getSubtable") else None
    if subtable is None:
        from fontTools.ttLib.tables._k_e_r_n import KernTable_format_0
        subtable = KernTable_format_0()
        subtable.version = 0
        subtable.coverage = 1
        subtable.kernTable = dict(kerning_dict)
        kern_table.kernTables = [subtable]
    font["kern"] = kern_table

    # 2. Современная таблица 'GPOS' через OpenType Feature код
    fea_lines = [
        "languagesystem DFLT dflt;",
        "languagesystem cyrl dflt;",
        "languagesystem latn dflt;",
        "feature kern {"
    ]
    for (g1, g2), val in sorted(kerning_dict.items()):
        fea_lines.append(f"    pos \\{g1} \\{g2} {val};")
    fea_lines.append("} kern;")

    fea_code = "\n".join(fea_lines)
    addOpenTypeFeaturesFromString(font, fea_code, tables=["GPOS"])

def auto_kern_font(input_ttf, output_ttf, tightness=1.08, steps=80):
    font = TTFont(input_ttf)
    cmap = font.getBestCmap()
    glyph_set = font.getGlyphSet()
    hmtx = font["hmtx"].metrics
    upm = font["head"].unitsPerEm

    char_to_glyph = {}
    profiles = {}

    y_min = font["head"].yMin
    y_max = font["head"].yMax

    for code, gname in cmap.items():
        ch = chr(code)
        segs = get_glyph_segments(glyph_set, gname, curve_steps=12)
        if segs:
            char_to_glyph[ch] = gname
            profiles[gname] = compute_profiles(segs, y_min, y_max, steps=steps)

    ref_char = "Н" if "Н" in char_to_glyph else ("H" if "H" in char_to_glyph else None)
    if ref_char:
        ref_g = char_to_glyph[ref_char]
        adv_ref = hmtx[ref_g][0]
        _, r_prof = profiles[ref_g]
        l_prof, _ = profiles[ref_g]
        valid = np.isfinite(r_prof) & np.isfinite(l_prof)
        base_gap = float(np.median((adv_ref + l_prof[valid]) - r_prof[valid]))
    else:
        base_gap = upm * 0.12

    target_gap = base_gap / tightness
    min_allowed_gap = max(upm * 0.035, target_gap * 0.45)
    max_kern = int(upm * 0.22)

    print(f"UPM={upm} | Эталонный просвет={base_gap:.1f} | Целевой={target_gap:.1f} | Мин. зазор={min_allowed_gap:.1f}")

    kerning_dict = {}
    for ch1, ch2 in generate_candidate_pairs():
        if ch1 not in char_to_glyph or ch2 not in char_to_glyph:
            continue
        g1 = char_to_glyph[ch1]
        g2 = char_to_glyph[ch2]
        adv1 = hmtx[g1][0]

        val = calc_pair_kern(profiles[g1], profiles[g2], adv1, target_gap, min_allowed_gap, max_kern)
        if val != 0:
            kerning_dict[(g1, g2)] = val

    print(f"Рассчитано активных кернинговых пар: {len(kerning_dict)}")

    sample_check = ["Та", "Па", "Ко", "во", "Ра", "АТ", "ТА", "To", "Va", "Wo"]
    print("Примеры сдвигов:")
    for pair in sample_check:
        c1, c2 = pair[0], pair[1]
        if c1 in char_to_glyph and c2 in char_to_glyph:
            v = kerning_dict.get((char_to_glyph[c1], char_to_glyph[c2]), 0)
            print(f"  '{pair}': {v:+d}")

    write_kern_and_gpos(font, kerning_dict)
    font.save(output_ttf)
    print(f"Сохранено в: {output_ttf}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Автоматический оптический кернинг через fontTools.")
    parser.add_argument("-i", "--input", required=True, help="Входной .ttf или .otf")
    parser.add_argument("-o", "--output", required=True, help="Выходной .ttf или .otf с кернингом")
    parser.add_argument("--tightness", type=float, default=1.08,
                        help="Коэффициент плотности сближения (1.0 = как у НН, 1.08 = чуть плотнее под свесами)")
    args = parser.parse_args()

    auto_kern_font(args.input, args.output, tightness=args.tightness)
