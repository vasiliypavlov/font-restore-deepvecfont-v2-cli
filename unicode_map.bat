@echo off
chcp 65001 > nul
setlocal EnableDelayedExpansion

if "%~1"=="" (
    echo Перетащите файлы или папку на этот .bat файл.
    pause
    exit /b
)

echo File Name                 ^| Symbol
echo ------------------------------------

for %%A in (%*) do (
    if exist "%%~A\" (
        for %%F in ("%%~A\*.*") do (
            call :ProcessFile "%%~nxF"
        )
    ) else (
        call :ProcessFile "%%~nxA"
    )
)

echo.
pause
exit /b

:ProcessFile
set "FNAME=%~1"
powershell -NoProfile -Command "$f = $env:FNAME; $b = [IO.Path]::GetFileNameWithoutExtension($f); if ($b -match '^(?:U\+|0x|uni)?([0-9A-Fa-f]{4,6})$') { $c = [Char]::ConvertFromUtf32([Convert]::ToInt32($matches[1], 16)); Write-Output ('{0,-25} | {1}' -f $f, $c) } else { Write-Output ('{0,-25} | [Не распознан]' -f $f) }"
exit /b
