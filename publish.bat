@echo off
rem Publishes the flight delay project to GitHub (JMJaber/cds-4003).
rem Run it from the VS Code terminal:   .\publish.bat
cd /d "%~dp0"

rem 1) Move the old cancellation project files into a local backup folder (nothing is deleted)
if not exist _old_cancellation_project mkdir _old_cancellation_project
for %%F in (src app_data models reports docs data deployment.ipynb prepare_data.py train.py Flight_Cancellation_Report.docx) do (
    if exist "%%F" move "%%F" _old_cancellation_project\ >nul
)

rem 2) Commit everything and push
git add -A
git commit -m "Flight delay prediction project (CRISP-DM)"
git push origin main

echo.
echo Done. Check https://github.com/JMJaber/cds-4003
pause
