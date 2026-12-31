@echo off
setlocal
set "findvs=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
for /f "usebackq tokens=*" %%i in (`"%findvs%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "vs=%%i"
if not defined vs (
  echo Visual Studio C++ x64 build tools are required to build the V5 worker.
  exit /b 1
)
call "%vs%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
if not exist "%~1" mkdir "%~1"
pushd "%~1" || exit /b 1
cl /nologo /std:c++17 /O2 /fp:precise /EHsc /MT /LD /DAF_FRONT_TIES "%~dp0fit_queries.cpp" "%~dp0depth.cpp" /link /out:fit_queries.dll /Brepro || exit /b 1
popd
