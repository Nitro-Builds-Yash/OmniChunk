@echo off
rem Run from anywhere: switch to the repo root first.
cd /d "%~dp0.."
call ".venv\Scripts\activate.bat"
python scripts\run_app_ngrok.py
