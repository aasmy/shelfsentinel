@echo off
title ShelfSentinel
cd /d "%~dp0"

rem first time: make the virtual env
if not exist .venv\Scripts\activate.bat (
    echo == making .venv, first time only ==
    python -m venv .venv || goto fail
)
call .venv\Scripts\activate.bat

if not exist .env (
    echo == no .env yet, copy .env.example to .env and put your GEMINI_API_KEY in it ==
    echo == without it everything still runs, but visits are not checked by gemini ==
)

echo == installing packages (first time takes a few minutes) ==
pip install -q -r requirements.txt || goto fail

echo == dashboard opens in a new window / your browser ==
start "ShelfSentinel dashboard" cmd /k "call .venv\Scripts\activate.bat && streamlit run src\shelfsentinel\dashboard\app.py"

echo == live mode: ENTER = use the zones, EDIT ZONES to fix them, END VISIT when done, STOP or q to quit ==
python scripts\run_live.py %*
pause
exit /b

:fail
echo.
echo something went wrong, see above
pause
