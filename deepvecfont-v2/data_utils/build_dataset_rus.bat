@echo off
chcp 65001 >nul
cd /d "%~dp0"

set FFPYTHON="C:\Program Files\FontForgeBuilds\bin\ffpython.exe"

echo [1/4] Конвертация TTF в SFD...
%FFPYTHON% convert_ttf_to_sfd.py --split train --language rus 1>con 2>nul
if errorlevel 1 goto :error
%FFPYTHON% convert_ttf_to_sfd.py --split test --language rus 1>con 2>nul
if errorlevel 1 goto :error

echo [2/4] Рендеринг растровых глифов (64x64)...
python write_glyph_imgs.py --split train --language rus
if errorlevel 1 goto :error
python write_glyph_imgs.py --split test --language rus
if errorlevel 1 goto :error

echo [3/4] Упаковка датасета и расчет mean/stddev...
python write_data_to_dirs.py --split train --language rus
if errorlevel 1 goto :error
python write_data_to_dirs.py --split test --language rus
if errorlevel 1 goto :error

echo [4/4] Расчет вспомогательных точек кривых Безье...
python relax_rep.py --split train --language rus --max_len 81 --n_chars 64
if errorlevel 1 goto :error
python relax_rep.py --split test --language rus --max_len 81 --n_chars 64
if errorlevel 1 goto :error

echo.
echo ГОТОВО! Датасет успешно собран.
pause
exit /b 0

:error
echo.
echo [ОШИБКА] Сбой на одном из этапов!
pause
exit /b 1
