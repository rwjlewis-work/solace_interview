@echo off
setlocal
cd /d "%~dp0"
where uv >nul 2>nul
if errorlevel 1 (echo Install uv from https://docs.astral.sh/uv/getting-started/installation/ & exit /b 1)
if not exist ".env" copy ".env.example" ".env" >nul
echo Resolving pinned Python 3.11 dependencies and refreshing uv.lock...
uv lock
if errorlevel 1 exit /b 1
uv sync
if errorlevel 1 exit /b 1
where ollama >nul 2>nul
if errorlevel 1 (echo Install Ollama for Windows from https://ollama.com/download & exit /b 1)
ollama pull qwen3.5:9b
if errorlevel 1 exit /b 1
ollama pull qwen3-embedding:0.6b
if errorlevel 1 exit /b 1
echo Setup complete. Run run_local.bat
endlocal
