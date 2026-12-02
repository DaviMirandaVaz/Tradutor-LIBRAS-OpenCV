@echo off
chcp 65001 >nul
title Tradutor de LIBRAS - OpenCV + CVZone + Morfologia Matematica
cd /d "%~dp0"

echo ==============================================================
echo  TRADUTOR DE LIBRAS EM TEMPO REAL - OPENCV + CVZONE + PDI
echo ==============================================================
echo.

REM Detecta o comando Python disponivel no computador (python ou py)
set "PY_CMD="
where python >nul 2>&1 && set "PY_CMD=python"
if "%PY_CMD%"=="" (
    where py >nul 2>&1 && set "PY_CMD=py"
)

if "%PY_CMD%"=="" (
    echo [ERRO] Python nao encontrado neste computador!
    echo Instale o Python 3.10+ em https://www.python.org/downloads/
    echo (Marque a opcao "Add Python to PATH" durante a instalacao).
    pause
    exit /b 1
)

REM Cria o ambiente virtual local se ainda nao existir
if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Criando ambiente virtual local (.venv)...
    %PY_CMD% -m venv .venv
    if errorlevel 1 (
        echo [ERRO] Falha ao criar ambiente virtual.
        pause
        exit /b 1
    )
    echo [2/3] Instalando dependencias (OpenCV, MediaPipe, CVZone, NumPy, pyttsx3)...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip >nul 2>&1
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERRO] Falha ao instalar dependencias. Verifique sua conexao com a internet.
        pause
        exit /b 1
    )
) else (
    echo [OK] Ambiente virtual encontrado.
)

echo [3/3] Iniciando Tradutor de LIBRAS na webcam...
echo.
".venv\Scripts\python.exe" tradutor_libras.py
pause
