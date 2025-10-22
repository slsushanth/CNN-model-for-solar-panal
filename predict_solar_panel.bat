@echo off
echo Solar Panel Detection - Image Prediction
echo ========================================

echo Activating virtual environment...
call .venv\Scripts\activate

echo Starting prediction system...
python predict_image.py

echo Press any key to exit...
pause
