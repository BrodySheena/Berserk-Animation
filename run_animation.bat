@echo off
cd /d "%~dp0"
where py >nul 2>nul && (py void_animation.py) || (python void_animation.py)
if errorlevel 1 pause
