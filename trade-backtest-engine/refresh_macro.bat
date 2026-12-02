@echo off
rem Daily macro data refresh for the Donchian paper bot (see fetch_macro_data.py).
rem Runs from this file's folder so Task Scheduler can start it from anywhere.
cd /d "%~dp0"
if not exist logs mkdir logs
echo ==== %date% %time% >> logs\macro_refresh.log
python fetch_macro_data.py >> logs\macro_refresh.log 2>&1
