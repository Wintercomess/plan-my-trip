@echo off
cd /d "%~dp0"

REM Redirect HOME to a temp folder so Streamlit never writes to the locked
REM C:\Users\<you>\.streamlit (which causes "Access is denied" on some PCs).
REM Using TEMP (outside the project) keeps the project folder clean.
set "PMT_HOME=%TEMP%\plan_my_trip_home"
if not exist "%PMT_HOME%" mkdir "%PMT_HOME%"
set "HOME=%PMT_HOME%"
set "USERPROFILE=%PMT_HOME%"
set STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

python -c "import streamlit" 2>nul || pip install -r requirements.txt
streamlit run app.py
