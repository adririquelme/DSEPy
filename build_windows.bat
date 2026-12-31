@echo off
rem Build DSEPy.exe in dist\DSEPy. The messages are saved in build_log.txt.
rem Python 3.12 is used if it is installed. Otherwise, the Python install manager
rem extracts it in build_python, without changing the installed versions.
setlocal
cd /d "%~dp0"
set "LOG=build_log.txt"
echo DSEPy build %DATE% %TIME% > "%LOG%"
set "PY=py -3.12"
if exist build_env\Scripts\python.exe goto :packages
py -3.12 --version >> "%LOG%" 2>&1 && goto :environment
set "PY=build_python\python.exe"
if exist build_python\python.exe goto :environment
echo Downloading Python 3.12 in build_python...
pymanager install --target=build_python 3.12 >> "%LOG%" 2>&1 || goto :error
:environment
echo Creating the environment...
%PY% -m venv build_env >> "%LOG%" 2>&1 || goto :error
:packages
echo Installing the packages. This takes some minutes...
build_env\Scripts\python.exe -m pip install --disable-pip-version-check -r requirements-standalone.txt pyinstaller pytest >> "%LOG%" 2>&1 || goto :error
echo Running the tests...
build_env\Scripts\python.exe -m pytest -q >> "%LOG%" 2>&1 || goto :error
echo Building the program...
build_env\Scripts\python.exe -m PyInstaller --noconfirm dsepy.spec >> "%LOG%" 2>&1 || goto :error
echo Checking the program...
start "" /wait dist\DSEPy\DSEPy.exe --self-test || goto :error
if exist self_test.txt type self_test.txt >> "%LOG%"
echo FINISHED >> "%LOG%"
echo.
echo Finished: dist\DSEPy\DSEPy.exe
pause
exit /b 0
:error
echo FAILED >> "%LOG%"
echo.
echo The program could not be built. Read build_log.txt.
pause
exit /b 1
