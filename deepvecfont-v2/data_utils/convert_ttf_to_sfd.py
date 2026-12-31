import fontforge  # noqa
import os
import shutil
import argparse

def convert_mp(opts):
    """Convert all fonts to sfd files (single-process safe for Windows ffpython)"""
    with open(f"../data/char_set/{opts.language}.txt", 'r', encoding='utf-8') as f:
        charset = f.read().strip()
        
    charset_lenw = len(str(len(charset)))
    fonts_file_path = os.path.join(opts.ttf_path, opts.language)
    sfd_path = os.path.join(opts.sfd_path, opts.language)
    
    ttf_fnames = []
    for root, dirs, files in os.walk(os.path.join(fonts_file_path, opts.split)):
        ttf_fnames = [f for f in files if f.lower().endswith(('.ttf', '.otf'))]
        break
    
    font_num = len(ttf_fnames)
    print(f"[{opts.split}] Найдено шрифтов: {font_num}")

    for i in range(font_num):
        font_id = os.path.splitext(ttf_fnames[i])[0]
        split = opts.split
        font_name = ttf_fnames[i]
        
        font_file_path = os.path.join(fonts_file_path, split, font_name)
        try:
            cur_font = fontforge.open(font_file_path)
        except Exception as e:
            print(f"[{i+1}/{font_num}] Cannot open {font_name}: {e}")
            continue

        missing_chars = [c for c in charset if ord(c) not in cur_font]
        if missing_chars:
            print(f"[{i+1}/{font_num}] Skipping {font_name}: missing {len(missing_chars)} glyphs")
            cur_font.close()
            continue

        target_dir = os.path.join(sfd_path, split, "{}".format(font_id))
        if not os.path.exists(target_dir):
            os.makedirs(target_dir)

        try:
            cur_font.is_quadratic = False
            cur_font.selection.all()
            for g in cur_font.selection.byGlyphs:
                g.unlinkRef()
            cur_font.simplify(1.0)

            for char_id, char in enumerate(charset):
                desc_path = os.path.join(target_dir, '{}_{num:0{width}}.txt'.format(font_id, num=char_id, width=charset_lenw))
                with open(desc_path, 'w', encoding='utf-8') as char_description:
                    if opts.language in ['chn', 'rus']:
                        cur_font.selection.select(ord(char))
                    else:
                        cur_font.selection.select(char)
                        
                    cur_font.copy()

                    new_font_for_char = fontforge.font()
                    target_slot = 'A'
                    new_font_for_char.selection.select(target_slot)
                    new_font_for_char.paste()
                    new_font_for_char.fontname = "{}_".format(font_id) + font_name

                    new_font_for_char.save(os.path.join(target_dir, '{}_{num:0{width}}.sfd'.format(font_id, num=char_id, width=charset_lenw)))

                    char_description.write(str(ord(target_slot)) + '\n')
                    char_description.write(str(new_font_for_char[target_slot].width) + '\n')
                    char_description.write(str(new_font_for_char[target_slot].vwidth) + '\n')
                    char_description.write('{num:0{width}}'.format(num=char_id, width=charset_lenw) + '\n')
                    char_description.write('{}'.format(font_id))
                    new_font_for_char.close()
            print(f"[{i+1}/{font_num}] OK: {font_name}")
        except Exception as e:
            print(f"[{i+1}/{font_num}] Error processing {font_name}: {e}")
            shutil.rmtree(target_dir, ignore_errors=True)

        cur_font.close()

def main():
    parser = argparse.ArgumentParser(description="Convert ttf fonts to sfd fonts")
    parser.add_argument("--language", type=str, default='eng', choices=['eng', 'chn', 'rus'])
    parser.add_argument("--ttf_path", type=str, default='../data/font_ttfs')
    parser.add_argument('--sfd_path', type=str, default='../data/font_sfds')
    parser.add_argument('--split', type=str, default='train')
    opts = parser.parse_args()
    convert_mp(opts)

if __name__ == "__main__":
    main()
