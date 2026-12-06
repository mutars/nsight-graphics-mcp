param(
    [string]$OutDir = (Join-Path $PSScriptRoot 'build')
)

$ErrorActionPreference = 'Stop'
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
Import-Module (Join-Path $vs 'Common7\Tools\Microsoft.VisualStudio.DevShell.dll')
Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -no_logo' | Out-Null

New-Item -ItemType Directory -Force $OutDir | Out-Null
Push-Location $OutDir
try {
    $source = Join-Path $PSScriptRoot 'timing_shim.cpp'
    cl /nologo /std:c++20 /O2 /MT /EHsc /W4 /LD /DUNICODE /D_UNICODE $source /Fe:d3d12.dll
    if ($LASTEXITCODE -ne 0) {
        throw "cl failed with exit code $LASTEXITCODE"
    }
}
finally {
    Pop-Location
}
Join-Path $OutDir 'd3d12.dll'
