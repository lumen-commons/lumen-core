$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
Set-Location ..
py -3.14 -m venv .node-venv
if ($LASTEXITCODE -ne 0) { throw "Python 3.14 venv failed" }
$python = ".\.node-venv\Scripts\python.exe"
& $python -m pip install --only-binary=:all: -r requirements-node.txt
if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed" }
Write-Host "Installed locally. No service started. Read research/LUM-007.md before use."
