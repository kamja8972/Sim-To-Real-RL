@echo off
REM Sim-to-Real Quant Trading System - one-command demo (make not required on Windows).
REM Usage:
REM   scripts\demo.cmd          fast demo: data, golden, parity (T2), tests, T3, Monte Carlo
REM   scripts\demo.cmd -Full    + PPO training (~40s) before T3
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_all.ps1" %*
