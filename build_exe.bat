@echo off
REM Build a standalone Windows .exe (run from this folder).
pip install -r requirements.txt
pyinstaller --noconfirm --onefile --windowed --name PaperSearch ^
  --add-data "data;data" ^
  --hidden-import matplotlib.backends.backend_tkagg ^
  main.py
echo.
echo Done. Your app is in dist\PaperSearch.exe
pause
