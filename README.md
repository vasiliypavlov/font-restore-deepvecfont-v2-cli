# Font restore deepvecfont v2 cli

**Язык / Language:** [Русский](#russian) | [English](#english)

<a id="russian"></a>
## Русская версия

# dvf2_font_restore_cli.py

Самостоятельный скрипт для достройки недостающих заглавных и строчных латинских букв (`A–Z`, `a–z`) по неполному шрифту (`.ttf`/`.otf`), папке с изображениями или одному изображению (также заложена поддержка будущих кириллических чекпоинтов). Скрипт использует модифицированную версию deepvecfont-v2 для Windows, без FontForge.

При реставрации исторических или неполных шрифтов (по вывескам, обложкам или фрагментам наборов) главная сложность — точно достроить недостающие знаки, не разрушив пластический ритм, пропорции и контраст оригинальной гарнитуры.

Большинство современных решений в этой области — растровые img2img- и style-transfer-модели (FontDiffuser, MX-Font, LF-Font, VQ-Font, zi2zi). Все они работают по принципу переноса текстуры: требуют заранее подобрать нейтральный «скелетный» символ (Content Image) и натягивают на него стиль референса. Если пропорции донора не совпадают с восстанавливаемым шрифтом, диффузия или GAN искажают геометрию знака и требуют последующей растровой трассировки.
DeepVecFont-v2 Local CLI решает задачу иначе:

* Прямая генерация вектора (кривых Безье) без промежуточного растра и трассировки, с выводом сразу в валидный `.ttf` / `.otf`.
* Работа без «скелета-донора»: модель восстанавливает пропорции, ширину и форму недостающих букв исключительно по 4–8 имеющимся опорным глифам из латентного пространства.
* Роль в пайплайне реставратора: нейросеть выступает как «визуальный компас», помогая дизайнеру уловить характер и пластику недостающих букв без отсебятины.

Для коммерческого уровня чистый контур для продакшена всё равно строится параметрически или по модульной скелетной сетке. В профессиональной среде параметры шрифта предварительно измеряют скриптовыми обвязками на базе fontTools или плагинами внутри редакторов — например, FontAudit / Glyph Inspector в FontLab, StemPlow / Show Stems в Glyphs, а также fontbakery / ttfautohint из Google Fonts; они автоматически вычисляют толщину основного штамба (stem), толщину волосяного штриха (hairline), угол наклона италика (italicAngle), высоту строчных (x-height), выносные элементы и величину оптических свесов (overshoot). Затем дизайнер строит в Illustrator только центральный скелет (однолинейный контур) будущей буквы и задаёт вычисленные параметры пера/штриха — и в дело вступают параметрические движки: классический METAFONT Дональда Кнута, его современные наследники вроде Metaflop / Fontra или плагины «обводки по скелету» (Noodler / BroadNib в Glyphs и расширение Expand Stroke / Width Tool в Illustrator с последующей чисткой узлов в FontForge). Нейросетевой результат в этом пайплайне остаётся «визуальным компасом», а финальная геометрия знака собирается уже параметрически.

**Связка с векторной реконструкцией (VecFontSDF):** при генерации DeepVecFont-v2 создаёт серию вариантов для каждой буквы, позволяя выбрать наиболее удачный по пластике глиф — даже если его первичный векторный контур содержит артефакты. Такой отобранный образец можно дополнительно прогнать через [VecFontSDF](https://github.com/ymxbj/VecFontSDF) — модель на базе полей знаковых расстояний (SDF), которая выступает как умный «трассировщик-реконструктор» и преобразует растровое изображение конкретной буквы в чистые квадратичные кривые Безье гораздо аккуратнее классического Potrace.

> **Важно:** в этом проекте находится **не оригинальная копия** [deepvecfont-v2](https://github.com/yizhiwang96/deepvecfont-v2), а **модифицированная версия, адаптированная для ОС Windows** (`dvf2_font_restore_cli.py` — работа скрипта без FontForge целиком на `fontTools`, однопоточный запуск `data_utils`, поддержка NumPy 2.x, патчи совместимости, ускоренная точечная перерисовка отдельных букв, диагностика застрявших контуров и усиленный экспорт TTF/OTF для Windows Font Viewer / DirectWrite).

## Обязательная загрузка чекпоинта для латиницы

Для работы с **латинскими буквами** необходимо обязательно скачать предобученный чекпоинт (например, `600.ckpt`):

Используемый чекпоинт от авторов проекта `yizhiwang96/deepvecfont-v2` можно найти в [OneDrive](https://1drv.ms/u/s!AkDQSKsmQQCghdBAA2WANQ3KcNV6uQ?e=p6NMIP) или [BaiduYun](https://pan.baidu.com/s/1zyVBDazvSVIAGnmHQHO1GA) (пароль: `pmr2`). Разместите папку `data` в корневом каталоге.

- Положите скачанный файл весов (например, `600.ckpt`) в папку со скриптом или укажите путь к нему через `--ckpt`.
- Если вы также скачиваете датасет, поместите папку `data` в корневой каталог репозитория (`deepvecfont-v2/data`).

Для кириллицы чекпоинт [`80_2800.ckpt`](https://github.com/vasiliypavlov/font-restore-deepvecfont-v2-cli/releases/download/v0.2.4/80_2800.ckpt).

- Кириллица (А–Я, а–я без Ёё), 64 символа
- 8 символов (базовый набор: А, В, Н, О, а, д, к, о)
- 81 шаг (до 80 команд Безье под засечки и сложные знаки)
- Кириллическая антиква (контраст штрихов, засечки, выносные элементы)
- 600 эпох на 1 030 русских шрифтах + 80 эпох Fine-Tuning на 277 антиквах

> Вы можете сами создать чекпоинт при наличии технических возможностей и навыков. В папке `deepvecfont-v2` есть все необходимые инструменты для выполнения этой работы.

## Особенности

- **Без FontForge**: подготовка `.sfd` (SplineSet), рендер эталонов и сборка итогового `.ttf`/`.otf` выполняются целиком на `fontTools` (совместимо с обычным Python на Windows).
- **Авто-клон репозитория**: при первом запуске автоматически скачивает `yizhiwang96/deepvecfont-v2` и применяет патчи совместимости (однопоточность, NumPy 2.x, отключение отбраковки дублей).
- **Сохранение существующих символов**: цифры, знаки препинания и прочие глифы переносятся в выходной шрифт **только если они уже были во входном шрифте**.
- **Автовыбор лучшего сэмпла + ручная замена**: сохраняет контактный лист `candidates_preview.png` и `selection.json`, позволяя мгновенно пересобрать шрифт через `--pick` и `--repack-only` без повторного запуска нейросети.

## Установка

1. Установите системные утилиты (должны быть в `PATH`):
   - **FontForge**: `winget install -e --id FontForge.FontForge`
   - **Potrace** (нужен для режима изображений): https://potrace.sourceforge.net/ (или `brew install potrace` / `sudo apt-get install potrace`)
2. Установите Python-пакеты:
   ```bash
   pip install -r requirements.txt
   ```
   *(Для GPU-ускорения установите `torch` / `torchvision` с поддержкой вашей версии CUDA с https://pytorch.org/.)*

## Примеры запуска

### 1. Достройка неполного шрифта (`.ttf` / `.otf`)
```bash
python dvf2_font_restore_cli.py -i incomplete.ttf -o restored.ttf --ckpt 600.ckpt
```

```bash
python dvf2_font_restore_cli.py -i incomplete.ttf -o restored_cyrillic.ttf --script cyrillic --ckpt 80_2800.ckpt
```

### 2. Генерация по папке с изображениями (например, карты Таро)
```bash
python dvf2_font_restore_cli.py -i ./cards -o tarot_latin.ttf --ckpt 600.ckpt --search-mode bottom
```

### 3. Генерация по одному изображению
```bash
python dvf2_font_restore_cli.py -i ./sheet.png -o sheet.otf --ckpt 600.ckpt --search-mode full
```

### 4. Ручная замена отдельных букв после просмотра `dvf2_work/candidates_preview.png`
```bash
python dvf2_font_restore_cli.py -i incomplete.ttf -o restored.ttf --work-dir ./dvf2_work --pick B=3,g=5,Q=1 --repack-only
```

### 5. Перенос латинских гомоглифов
```bash
python dvf2_font_restore_cli.py -i latin.ttf -o homoglyphs.ttf --work-dir ./dvf2_work --repack-only --homoglyphs strict
```

## Основные параметры CLI

| Параметр | По умолчанию | Назначение |
| --- | --- | --- |
| `-i`, `--input` | *(обязат.)* | Путь к `.ttf`/`.otf`, папке с изображениями или одному изображению |
| `-o`, `--output` | *(обязат.)* | Путь к выходному файлу `.ttf` или `.otf` |
| `--ckpt` | `600.ckpt` | Путь к файлу весов DeepVecFont-v2 |
| `--repo-dir` | `./deepvecfont-v2` | Папка репозитория (автоматически клонируется при отсутствии) |
| `--work-dir` | `./dvf2_work` | Рабочая папка (глифы, SVG-кандидаты, `candidates_preview.png`, `selection.json`, `font_specimen.png`) |
| `--search-mode` | `bottom` | Зона поиска текста для картинок: `full`, `bottom`, `top`, `center` |
| `--ocr-conf` | `0.35` | Порог уверенности EasyOCR |
| `--blur` | `0.0` | Размытие PNG перед векторизацией potrace |
| `--n-samples` | `10` | Количество вариантов на каждую отсутствующую букву |
| `--ref-nshot` | `0` | Ограничить число эталонных букв (`0` — использовать все найденные) |
| `--cpu` | `false` | Принудительный запуск на CPU |
| `--pick` | `""` | Ручной выбор сэмплов: `B=3,g=5,Q=1` |
| `--repack-only` | `false` | Быстрая пересборка шрифта из готовых SVG без инференса |
| `--save-svg-zip` | `false` | Дополнительно сохранить архив всех SVG в `--work-dir` |
| `--homoglyphs` | `none` | Копировать латинские омоглифы в отдельные кириллические ячейки Unicode: `none`, `strict` (18 точных совпадений), `extended` (+ `k/Ё/ё/І/Ї/Ј/Ѕ`) |
| `--homoglyphs-overwrite` | `false` | Перезаписывать уже существующие кириллические глифы при `--homoglyphs` |
| `--candidates` | `none` | Выгрузить все SVG/PNG кандидаты в папку `candidates/U+XXXX_<символ>` / `(требует --ckpt)`: `all` = только отсутствующие, либо явный набор символов (напр. `Aaf` — можно включая уже существующие, без перезаписи оригиналов). |

## Обновление (совместимость с 600.ckpt, интерактивная перерисовка и кириллица)

- `--ref-nshot` по умолчанию `0` — автоматически считывается из чекпоинта (`4` для `600.ckpt`).
- `--refs E,O,A,S` — ручной выбор 4 эталонных букв (по умолчанию выбираются 4 разнообразные буквы из разных стилевых групп).
- `--fill-rule nonzero|evenodd` — правило заливки SVG при превью и автоотборе (по умолчанию `nonzero`, как в самом SVG и TrueType/OpenType; поддерживает 2× суперсэмплинг и авто-масштабирование карточек превью).
- `--svg-variant refined|wo_refine|both` — выбор варианта SVG из кэша DeepVecFont-v2: `refined` (по умолчанию), `wo_refine` (авторегрессионный контур до `parallel_decoder`) или `both` (показать оба варианта рядом).
- **Интерактивная перерисовка отдельных букв (в том числе оригинальных!)** с ускоренной точечной генерацией только выбранных символов (`DVF2_TARGET_CHAR_IDS`):
  ```bash
  python dvf2_font_restore_cli.py -i incomplete.ttf -o restored.ttf --work-dir ./dvf2_work --repack-only --interactive
  # или сразу указать буквы и число четвёрок эталонов:
  python dvf2_font_restore_cli.py -i incomplete.ttf -o restored.ttf --work-dir ./dvf2_work --repack-only --refine a,g,B --num-quads 4 --quad-samples 4
  ```
  Скрипт формирует лист `dvf2_work/refine_idXX_L.png` с заголовками по четвёркам (`a (O, C, R, D)` → `a1..a4`, `a (b, o, d, c)` → `a5..a8` и т. д.). Первые четвёрки автоматически предпочитают более простые контуры (без переусложнённых глифов вроде `Q`). Если DeepVecFont-v2 застревает на одной точке без EOS и линия замыкания режет букву «бабочкой», карточка помечается красной рамкой и `(!)` (также штрафуется при автоотборе). В консоли достаточно ввести `a7`, `a:7` или `7` (`0` — оставить текущий, `+` — добавить ещё четвёрки, `refs=l,o,p,v` — своя четвёрка, `s` — пропустить). Выбор сохраняется в `dvf2_work/selection_overrides.json`.
- **Поддержка будущих кириллических чекпоинтов (например, `600cyrlic.ckpt`)**:
  - `--script auto|latin|cyrillic` (по умолчанию `auto` — определяется по весам и имени файла).
  - `--char-num 64` (без `Ёё`) или `66` (с `Ёё`), `0` — автоопределение.
  - `--charset-file my_charset.txt` — произвольный UTF-8 порядок символов.
- **Перенос латинских омоглифов в кириллицу (опционально)**:
  - `--homoglyphs strict` добавляет 18 безопасных совпадений (`А←A, В←B, Е←E, К←K, М←M, Н←H, О←O, Р←P, С←C, Т←T, Х←X, а←a, е←e, о←o, р←p, с←c, у←y, х←x`) как отдельные кириллические глифы (исходные латинские не затрагиваются).
  - `--homoglyphs extended` дополнительно копирует `к←k, Ё←Ë, ё←ë, І←I, і←i, Ї←Ï, ї←ï, Ј←J, ј←j, Ѕ←S, ѕ←s` (если исходные глифы есть в шрифте).
  - По умолчанию уже существующие кириллические буквы не перезаписываются; чтобы разрешить замену, добавьте `--homoglyphs-overwrite`.
  ```bash
  python dvf2_font_restore_cli.py -i restored_latin.ttf -o restored_with_cyr_homoglyphs.ttf --work-dir ./dvf2_work --repack-only --homoglyphs strict
  ```
- **Экспорт TTF/OTF для Windows Font Viewer / DirectWrite**: усилены таблицы `OS/2`, `hmtx`, `head`, `name`, `post` и добавлена самопроверка сохранённого шрифта. Чтобы перепаковать уже готовый результат, выполните запуск с `--repack-only`.

<a id="english"></a>
## English version

# dvf2_font_restore_cli.py

A standalone script for completing missing uppercase and lowercase Latin letters (`A–Z`, `a–z`) from an incomplete font (`.ttf`/`.otf`), a folder of images, or a single image (support for future Cyrillic checkpoints is also included). The script uses a modified version of deepvecfont-v2 for Windows, without FontForge.

When restoring historical or incomplete fonts (from signs, covers, or fragments of typefaces), the main difficulty is accurately completing the missing characters without destroying the plastic rhythm, proportions, and contrast of the original typeface.

Most modern solutions in this area are raster img2img and style-transfer models (FontDiffuser, MX-Font, LF-Font, VQ-Font, zi2zi). They all work by texture transfer: they require a neutral “skeleton” character (Content Image) to be selected in advance and stretch the reference style onto it. If the donor's proportions do not match the font being restored, diffusion or GANs distort the geometry of the character and require subsequent raster tracing.
DeepVecFont-v2 Local CLI solves the task differently:

* Direct vector generation (Bézier curves) without an intermediate raster or tracing, outputting directly to a valid `.ttf` / `.otf`.
* Operation without a donor skeleton: the model restores proportions, width, and shape of missing letters solely from 4–8 available reference glyphs in latent space.
* Role in the restorer's pipeline: the neural network acts as a “visual compass,” helping the designer capture the character and plasticity of the missing letters without arbitrary invention.

For production-grade work, a clean outline is still built parametrically or on a modular skeleton grid. In professional practice, font parameters are first measured with script wrappers based on `fontTools` or editor plugins — for example, FontAudit / Glyph Inspector in FontLab, StemPlow / Show Stems in Glyphs, or Google Fonts' `fontbakery` / `ttfautohint`; they automatically calculate the main stem thickness, hairline thickness, italic angle (`italicAngle`), x-height, extenders, and optical overshoot. The designer then draws only the central skeleton (a single-line contour) of the future letter in Illustrator and sets the calculated pen/stroke parameters; at that point parametric engines take over: Donald Knuth's classic METAFONT, its modern successors such as Metaflop / Fontra, or skeleton-outline plugins (Noodler / BroadNib in Glyphs and Expand Stroke / Width Tool in Illustrator, followed by node cleanup in FontForge). In this pipeline, the neural-network result remains a “visual compass,” while the final geometry of the character is assembled parametrically.

**Link with vector reconstruction (VecFontSDF):** during generation, DeepVecFont-v2 creates a series of variants for each letter, allowing you to choose the glyph with the best plastic character — even if its initial vector outline contains artifacts. Such a selected sample can additionally be passed through [VecFontSDF](https://github.com/ymxbj/VecFontSDF) — an SDF-based model that acts as a smart “tracer-reconstructor” and converts a raster image of a specific letter into clean quadratic Bézier curves much more accurately than classic Potrace.

> **Important:** this project does **not** contain an original copy of [deepvecfont-v2](https://github.com/yizhiwang96/deepvecfont-v2), but a **modified version adapted for Windows** (`dvf2_font_restore_cli.py` — the script works without FontForge entirely on `fontTools`, single-threaded `data_utils` launch, NumPy 2.x support, compatibility patches, accelerated point redraw of individual letters, diagnostics of stuck contours, and enhanced TTF/OTF export for Windows Font Viewer / DirectWrite).

## Required checkpoint download for Latin

To work with **Latin letters**, you must download a pretrained checkpoint (e.g., `600.ckpt`):

The checkpoint used by the project authors `yizhiwang96/deepvecfont-v2` can be found on [OneDrive](https://1drv.ms/u/s!AkDQSKsmQQCghdBAA2WANQ3KcNV6uQ?e=p6NMIP) or [BaiduYun](https://pan.baidu.com/s/1zyVBDazvSVIAGnmHQHO1GA) (password: `pmr2`). Place the `data` folder in the root directory.

- Put the downloaded weights file (e.g., `600.ckpt`) into the script folder or specify its path via `--ckpt`.
- If you also download the dataset, place the `data` folder in the repository root (`deepvecfont-v2/data`).

For Cyrillic, use checkpoint [`80_2800.ckpt`](https://github.com/vasiliypavlov/font-restore-deepvecfont-v2-cli/releases/download/v0.2.4/80_2800.ckpt).

- Cyrillic (А–Я, а–я without Ёё), 64 characters
- 8 characters (base set: А, В, Н, О, а, д, к, о)
- 81 steps (up to 80 Bézier commands for serifs and complex characters)
- Cyrillic serif typeface (stroke contrast, serifs, extenders)
- 600 epochs on 1,030 Russian fonts + 80 fine-tuning epochs on 277 serif fonts

> You can create a checkpoint yourself if you have the technical capabilities and skills. The `deepvecfont-v2` folder contains all necessary tools for this work.

## Features

- **No FontForge**: preparation of `.sfd` (SplineSet), rendering of references, and assembly of the final `.ttf`/`.otf` are performed entirely with `fontTools` (compatible with regular Python on Windows).
- **Automatic repository clone**: on first launch, automatically downloads `yizhiwang96/deepvecfont-v2` and applies compatibility patches (single-threading, NumPy 2.x, disabling duplicate rejection).
- **Preservation of existing characters**: digits, punctuation marks, and other glyphs are transferred to the output font **only if they were already present in the input font**.
- **Automatic selection of the best sample + manual replacement**: saves the contact sheet `candidates_preview.png` and `selection.json`, allowing the font to be instantly rebuilt via `--pick` and `--repack-only` without rerunning the neural network.

## Installation

1. Install system utilities (they must be in `PATH`):
   - **FontForge**: `winget install -e --id FontForge.FontForge`
   - **Potrace** (needed for image mode): https://potrace.sourceforge.net/ (or `brew install potrace` / `sudo apt-get install potrace`)
2. Install Python packages:
   ```bash
   pip install -r requirements.txt
   ```
   *(For GPU acceleration, install `torch` / `torchvision` with support for your CUDA version from https://pytorch.org/.)*

## Usage examples

### 1. Completing an incomplete font (`.ttf` / `.otf`)
```bash
python dvf2_font_restore_cli.py -i incomplete.ttf -o restored.ttf --ckpt 600.ckpt
```

```bash
python dvf2_font_restore_cli.py -i incomplete.ttf -o restored_cyrillic.ttf --script cyrillic --ckpt 80_2800.ckpt
```

### 2. Generation from a folder of images (e.g., Tarot cards)
```bash
python dvf2_font_restore_cli.py -i ./cards -o tarot_latin.ttf --ckpt 600.ckpt --search-mode bottom
```

### 3. Generation from a single image
```bash
python dvf2_font_restore_cli.py -i ./sheet.png -o sheet.otf --ckpt 600.ckpt --search-mode full
```

### 4. Manual replacement of individual letters after viewing `dvf2_work/candidates_preview.png`
```bash
python dvf2_font_restore_cli.py -i incomplete.ttf -o restored.ttf --work-dir ./dvf2_work --pick B=3,g=5,Q=1 --repack-only
```

### 5. Transfer of Latin homoglyphs
```bash
python dvf2_font_restore_cli.py -i latin.ttf -o homoglyphs.ttf --work-dir ./dvf2_work --repack-only --homoglyphs strict
```

## Main CLI parameters

| Parameter | Default | Purpose |
| --- | --- | --- |
| `-i`, `--input` | *(required)* | Path to `.ttf`/`.otf`, a folder of images, or a single image |
| `-o`, `--output` | *(required)* | Path to the output `.ttf` or `.otf` file |
| `--ckpt` | `600.ckpt` | Path to the DeepVecFont-v2 weights file |
| `--repo-dir` | `./deepvecfont-v2` | Repository folder (automatically cloned if missing) |
| `--work-dir` | `./dvf2_work` | Working folder (glyphs, SVG candidates, `candidates_preview.png`, `selection.json`, `font_specimen.png`) |
| `--search-mode` | `bottom` | Text search area for images: `full`, `bottom`, `top`, `center` |
| `--ocr-conf` | `0.35` | EasyOCR confidence threshold |
| `--blur` | `0.0` | PNG blur before potrace vectorization |
| `--n-samples` | `10` | Number of variants for each missing letter |
| `--ref-nshot` | `0` | Limit the number of reference letters (`0` — use all found) |
| `--cpu` | `false` | Force CPU execution |
| `--pick` | `""` | Manual sample selection: `B=3,g=5,Q=1` |
| `--repack-only` | `false` | Fast font rebuild from ready SVG files without inference |
| `--save-svg-zip` | `false` | Additionally save an archive of all SVG files in `--work-dir` |
| `--homoglyphs` | `none` | Copy Latin homoglyphs into separate Cyrillic Unicode cells: `none`, `strict` (18 exact matches), `extended` (+ `k/Ё/ё/І/Ї/Ј/Ѕ`) |
| `--homoglyphs-overwrite` | `false` | Overwrite existing Cyrillic glyphs when using `--homoglyphs` |
| `--candidates` | `none` | Export all SVG/PNG candidates to the folder `candidates/U+XXXX_<character>/` (requires `--ckpt`): `all` = only those that are missing, or a specific set of characters (e.g., `Aaf` — can include characters that already exist, without overwriting the originals). |

## Update (compatibility with 600.ckpt, interactive redraw, and Cyrillic)

- `--ref-nshot` defaults to `0` — automatically read from the checkpoint (`4` for `600.ckpt`).
- `--refs E,O,A,S` — manual selection of 4 reference letters (by default, 4 diverse letters from different style groups are selected).
- `--fill-rule nonzero|evenodd` — SVG fill rule for preview and automatic selection (default `nonzero`, as in SVG itself and TrueType/OpenType; supports 2× supersampling and automatic scaling of preview cards).
- `--svg-variant refined|wo_refine|both` — selection of the SVG variant from the DeepVecFont-v2 cache: `refined` (default), `wo_refine` (autoregressive outline before `parallel_decoder`), or `both` (show both variants side by side).
- **Interactive redraw of individual letters (including original ones!)** with accelerated point generation of only selected characters (`DVF2_TARGET_CHAR_IDS`):
  ```bash
  python dvf2_font_restore_cli.py -i incomplete.ttf -o restored.ttf --work-dir ./dvf2_work --repack-only --interactive
  # or specify letters and the number of reference quartets immediately:
  python dvf2_font_restore_cli.py -i incomplete.ttf -o restored.ttf --work-dir ./dvf2_work --repack-only --refine a,g,B --num-quads 4 --quad-samples 4
  ```
  The script creates a sheet `dvf2_work/refine_idXX_L.png` with headings for quartets (`a (O, C, R, D)` → `a1..a4`, `a (b, o, d, c)` → `a5..a8`, etc.). The first quartets automatically prefer simpler contours (without overly complex glyphs such as `Q`). If DeepVecFont-v2 gets stuck at one point without EOS and the closing line cuts the letter like a “butterfly,” the card is marked with a red frame and `(!)` (and is also penalized during automatic selection). In the console, it is enough to enter `a7`, `a:7`, or `7` (`0` — keep the current one, `+` — add more quartets, `refs=l,o,p,v` — custom quartet, `s` — skip). The selection is saved to `dvf2_work/selection_overrides.json`.
- **Support for future Cyrillic checkpoints (e.g., `600cyrlic.ckpt`)**:
  - `--script auto|latin|cyrillic` (default `auto` — determined from weights and file name).
  - `--char-num 64` (without `Ёё`) or `66` (with `Ёё`), `0` — auto-detect.
  - `--charset-file my_charset.txt` — arbitrary UTF-8 character order.
- **Transfer of Latin homoglyphs to Cyrillic (optional)**:
  - `--homoglyphs strict` adds 18 safe matches (`А←A, В←B, Е←E, К←K, М←M, Н←H, О←O, Р←P, С←C, Т←T, Х←X, а←a, е←e, о←o, р←p, с←c, у←y, х←x`) as separate Cyrillic glyphs (the original Latin glyphs are not affected).
  - `--homoglyphs extended` additionally copies `к←k, Ё←Ë, ё←ë, І←I, і←i, Ї←Ï, ї←ï, Ј←J, ј←j, Ѕ←S, ѕ←s` (if the source glyphs exist in the font).
  - By default, existing Cyrillic letters are not overwritten; to allow replacement, add `--homoglyphs-overwrite`.
  ```bash
  python dvf2_font_restore_cli.py -i restored_latin.ttf -o restored_with_cyr_homoglyphs.ttf --work-dir ./dvf2_work --repack-only --homoglyphs strict
  ```
- **TTF/OTF export for Windows Font Viewer / DirectWrite**: the `OS/2`, `hmtx`, `head`, `name`, and `post` tables have been strengthened, and a self-check of the saved font has been added. To repack an already finished result, run with `--repack-only`.