@echo off
rem Starts TICK's data service + optimizer (the installed TICK version) when TICK Manager is not running.
cd /d "%~dp0"
python -c "import common; common.ensure_tick_services()"
pause
