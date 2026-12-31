@echo off
chcp 65001 >nul
cd /d "%~dp0"

set FFPYTHON="C:\Program Files\FontForgeBuilds\bin\ffpython.exe"

echo ===================================================
echo [1/4] Конвертация TTF в SFD через FontForge (test, eng)...
echo ===================================================
%FFPYTHON% convert_ttf_to_sfd.py --split test --language eng
if errorlevel 1 goto :error

echo.
echo ===================================================
echo [2/4] Рендеринг растровых глифов...
echo ===================================================
python write_glyph_imgs.py --split test --language eng
if errorlevel 1 goto :error

echo.
echo ===================================================
echo [3/4] Упаковка датасета...
echo ===================================================
python write_data_to_dirs.py --split test --language eng
if errorlevel 1 goto :error

echo.
echo ===================================================
echo [4/4] Расчет вспомогательных точек кривых Безье...
echo ===================================================
python relax_rep.py --split test --language eng --max_len 51 --n_chars 52
if errorlevel 1 goto :error

echo.
echo ===================================================
echo ГОТОВО! Тестовый датасет eng успешно собран.
echo ===================================================
pause
exit /b 0

:error
echo.
echo [ОШИБКА] Выполнение прервано из-за сбоя на одном из этапов!
pause
exit /b 1
