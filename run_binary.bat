call .venv\Scripts\activate.bat
if errorlevel 1 (
    echo Error: Could not activate virtual environment. Please run setup_demo.bat first.
    pause
    exit /b
)
echo Starting Binary Drowsiness Detection Demo...
streamlit run app_binary_demo.py
