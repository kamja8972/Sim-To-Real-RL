@echo off
set REPO=D:\=AI_DEV=\trading_DEV\Sim-to-Real 강화학습\GLM5.3flash@devo\repo
set PY=D:\TOOLS\Devo\resources\runtime\runtime\python\python.exe
cd /d "%REPO%"
"%PY%" research\tools\make_golden.py
if errorlevel 1 goto :fail
cd engine
cargo build --release --quiet
if errorlevel 1 goto :fail
.\target\release\qt-engine.exe parity
if errorlevel 1 goto :fail
echo ALL_PASSED
exit /b 0
:fail
echo FAILED
exit /b 1
