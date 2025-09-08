@echo off
py -3.11 -m venv .venv
call .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
echo [OK] Environment ready. Activate with: .venv\Scripts\activate
