1

https://github.com/google/fonts.git

git clone --depth 1 https://github.com/google/fonts.git

В convert_ttf_to_sfd.py добавлены:

• Поддержка --language rus в аргументах запуска.
• Безопасный выбор кириллического глифа через ord(char) (так FontForge гарантированно находит нужный символ в таблице Unicode шрифта).
• Проверка if ord(char) not in cur_font: — если в каком-то шрифте нет буквы Ё или он поврежден, скрипт аккуратно пропустит такой шрифт и удалит его неполную папку, чтобы не сломать дальнейшее обучение.
• Указание encoding='utf-8' при чтении rus.txt (критично для Windows и некоторых сборок Linux).

python3 convert_ttf_to_sfd.py --split train --language rus

---

2

python "collect_cyrillic_fonts.py"


Что именно делает скрипт

1. Проходит по лицензионным папкам (ofl, apache, ufl) внутри E:\gfonts\fonts.
2. Фильтрует вариативные шрифты (Variable Fonts) (файлы с [wght] и подобными тегами в имени) — в Google Fonts они идут одним файлом с осями, которые часто ломают или искажают контуры в старом DeepVecFont-v2.
3. Берет по 1 базовому начертанию (Regular) на семейство (с запасным вариантом на любой первый статический .ttf, если у акцидентного шрифта нет слова Regular в имени) — это гарантирует максимальное разнообразие стилей без перекоса датасета в сторону одного семейства.
4. Проверяет наличие всех 66 букв кириллицы (А-Я, а-я, Ё, ё) в таблице cmap шрифта.
5. Перемешивает и делит выборку (90% в train, 10% в test), копируя файлы сразу в структуру data/font_ttfs/rus/train и data/font_ttfs/rus/test.

---

Когда загрузите отобранные шрифты в data/font_ttfs/rus/train и data/font_ttfs/rus/test и создадите data/char_set/rus.txt, весь датасет соберется этими командами из папки data_utils:

# 1. TTF -> SFD
python3 convert_ttf_to_sfd.py --split train --language rus
python3 convert_ttf_to_sfd.py --split test --language rus

# 2. Рендер картинок 64x64
python3 write_glyph_imgs.py --split train --language rus
python3 write_glyph_imgs.py --split test --language rus

# 3. Упаковка в директории + расчет mean/stddev
python3 write_data_to_dirs.py --split train --language rus
python3 write_data_to_dirs.py --split test --language rus

# 4. Расчет вспомогательных точек Безье
python3 relax_rep.py --split train --language rus --max_len 51 --n_chars 66
python3 relax_rep.py --split test --language rus --max_len 51 --n_chars 66

---
Запускаем скрипты с помощю ffpython Без ошибки сериализации Windows 

Было (удаляем все 5 строк):
python
    processes = [mp.Process(target=process, args=(pid, font_num_per_process)) for pid in range(process_nums)]

    for p in processes:
        p.start()
    for p in processes:
        p.join()

Стало (оставляем 1 строку):
• В write_glyph_imgs.py:python
    process(0, font_num_per_process)

• В write_data_to_dirs.py (внутри create_db) и в relax_rep.py:python
    process(0)

• В write_data_to_dirs.py (внутри cal_mean_stddev):python
    process(0, return_dict)

(Следите за отступами: новая строка должна стоять ровно на том же уровне отступа — 4 пробела — где начиналось слово processes = ...).

---

pip install tensorboardX einops timm scikit-image cairosvg

