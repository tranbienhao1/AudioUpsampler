@echo off
py "%~dp0upsample.py" %*
if errorlevel 1 pause
