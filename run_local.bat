@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (echo Run setup_windows.bat first. & exit /b 1)
set LABS_MODEL=ollama:qwen3.5:9b
set LABS_EMBEDDINGS=ollama:qwen3-embedding:0.6b
set LABS_JUDGE_MODEL=ollama:qwen3.5:9b
set LANGSMITH_TRACING=false
".venv\Scripts\python.exe" scripts\run_local.py %*
endlocal
