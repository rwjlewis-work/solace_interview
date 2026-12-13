@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (echo Run setup_windows.bat first. & exit /b 1)
echo Windows 11 live smoke. GitHub Actions does not run this and does not start Ollama or Chroma.
set LABS_MODEL=ollama:qwen3.5:9b
set LABS_EMBEDDINGS=ollama:qwen3-embedding:0.6b
set LABS_JUDGE_MODEL=ollama:qwen3.5:9b
set LABS_VECTORSTORE=chroma
set LANGSMITH_TRACING=false
set PYTHONUNBUFFERED=1
".venv\Scripts\python.exe" scripts\windows_smoke.py %*
endlocal
