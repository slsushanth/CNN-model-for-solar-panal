@echo off
echo Checking Training Status...
echo ==========================

call .venv\Scripts\activate
python check_fast_training.py

echo Press any key to exit...
pause
