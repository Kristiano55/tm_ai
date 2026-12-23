@echo off
rem Paste a Trackmania Exchange map ID: downloads the map + record and fills them in in the settings.
cd /d "%~dp0"
python new_map.py
pause
