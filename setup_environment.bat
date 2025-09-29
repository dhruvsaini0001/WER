@echo off
REM Whisper Fine-tuning Environment Setup Script
REM =============================================

echo Creating fresh Python environment for Whisper fine-tuning...

REM Create virtual environment
python -m venv whisper_env
if errorlevel 1 (
    echo Failed to create virtual environment
    pause
    exit /b 1
)

REM Activate environment
call whisper_env\Scripts\activate

echo Installing PyTorch with CUDA support...
pip install torch==2.1.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu118

echo Installing Transformers and related packages...
pip install transformers==4.35.0 datasets==2.14.0 accelerate evaluate jiwer

echo Installing additional dependencies...
pip install pandas tqdm numpy

echo.
echo ================================
echo Environment setup complete!
echo ================================
echo.
echo To activate the environment in future:
echo   whisper_env\Scripts\activate
echo.
echo To run the training:
echo   python whisper_training_guide.py
echo.
pause