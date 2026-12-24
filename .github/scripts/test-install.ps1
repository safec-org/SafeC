# Runs install.ps1 against the newest published release, the ways the docs
# say to run it. CI runs this in Windows PowerShell 5.1 and PowerShell 7,
# which differ in what the script depends on (file encoding, JSON arrays).
#
#   powershell -File test-install.ps1 -Installer install.ps1 [-Clang]
#
# -Clang: a clang >= 21 is installed, so also build and run a project as in a
# new terminal. Without it, the script is expected to ask for one.
# Off Windows, what needs safec.exe or the user's environment is skipped.
param([Parameter(Mandatory)][string]$Installer, [switch]$Clang)
$ErrorActionPreference = "Stop"
$Installer = (Resolve-Path $Installer).Path
$onWindows = $env:OS -eq "Windows_NT"
$work = Join-Path ([IO.Path]::GetTempPath()) "safec install $([Guid]::NewGuid())"   # with spaces
New-Item -ItemType Directory $work, "$work/cache" | Out-Null
$env:TEST_CACHE = "$work/cache"
$env:TEST_BAD_SUMS = ""
$failed = 0
function Check($what, $ok, $detail) {
    if ($ok) { Write-Host "  [PASS] $what" }
    else { Write-Host "  [FAIL] $what"; if ($detail) { Write-Host "$detail" }; $script:failed++ }
}

# install.ps1 calls these instead of the cmdlets. They do the real requests,
# with CI's token (runners share the anonymous rate limit), and download each
# file once.
function Invoke-RestMethod($Uri, $Headers) {
    $h = @{} + $Headers
    if ($env:GITHUB_TOKEN -and $Uri -like "https://api.github.com/*") { $h["Authorization"] = "Bearer $env:GITHUB_TOKEN" }
    Microsoft.PowerShell.Utility\Invoke-RestMethod -Uri $Uri -Headers $h
}
function Invoke-WebRequest($Uri, $OutFile, [switch]$UseBasicParsing) {
    $cached = Join-Path $env:TEST_CACHE ($Uri -replace '[^A-Za-z0-9.]', '_')
    $ProgressPreference = "SilentlyContinue"
    if (-not (Test-Path $cached)) { Microsoft.PowerShell.Utility\Invoke-WebRequest -Uri $Uri -OutFile $cached -UseBasicParsing }
    if ($env:TEST_BAD_SUMS -and $Uri -like "*/SHA256SUMS") {
        (Get-Content $cached) -replace '^[0-9a-f]{8}', '00000000' | Set-Content $OutFile
    } else { Copy-Item $cached $OutFile }
}
# Runs a script block; its output (Write-Host's too) and whether it threw.
function Run($block) {
    $threw = $false; $out = @()
    try { & $block *>&1 | ForEach-Object { $out += "$_" } } catch { $threw = $true; $out += "$_" }
    [pscustomobject]@{ Threw = $threw; Out = ($out -join "`n") }
}
function Units($prefix) { (@(Get-ChildItem "$prefix/lib/*/std/*.units" -ErrorAction SilentlyContinue | ForEach-Object { $_.BaseName }) | Sort-Object) -join " " }

Write-Host "PowerShell $($PSVersionTable.PSVersion)"
$all = Invoke-RestMethod "https://api.github.com/repos/safec-org/SafeC/releases" @{}
$all = $all | Sort-Object published_at -Descending   # GitHub's order isn't by date
$newest = $all | Where-Object { $_.assets.name -contains "safec-windows-x86_64.zip" } | Select-Object -First 1
$stable = $all | Where-Object { -not $_.prerelease -and $_.assets.name -contains "safec-windows-x86_64.zip" } | Select-Object -First 1
$tag = if ($stable) { $stable.tag_name } else { $newest.tag_name }
Write-Host "Expecting $tag"

$bytes = [IO.File]::ReadAllBytes($Installer)
Check "install.ps1 is ASCII" (-not ($bytes | Where-Object { $_ -gt 127 } | Select-Object -First 1))

# -- The whole install, from a file
$p = Join-Path $work "full"
$r = Run { & $Installer -Prefix $p }
Check "install.ps1 -Prefix" (-not $r.Threw) $r.Out
Check "the checksum is verified" ($r.Out -match "Checksum verified") $r.Out
$release = @(Get-Content "$p/.release" -ErrorAction SilentlyContinue) -join "|"
Check ".release is $tag" ($release -eq $tag) $release
foreach ($t in "safec", "safeguard", "sc-lsp", "safec-doc") { Check "bin has $t.exe" (Test-Path "$p/bin/$t.exe") }
$allUnits = Units $p
Check "all std sections" (@($allUnits -split " ").Count -gt 5) $allUnits
if ($onWindows) {
    Check "safec starts and is $tag" ($r.Out -match [regex]::Escape("safec " + $tag.TrimStart("v"))) $r.Out
    if ($Clang) { Check "finds clang" ($r.Out -match "\[ok\]\s+clang: ") $r.Out }
    else { Check "asks for clang 21 or newer" ($r.Out -match "SafeC needs clang 21 or newer") $r.Out }
    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    Check "SAFEC_HOME is set for the user" ([Environment]::GetEnvironmentVariable("SAFEC_HOME", "User") -eq $p)
    Check "bin is on the user's PATH" (($userPath -split ";") -contains (Join-Path $p "bin")) $userPath
}

# -- A new terminal: only the saved environment
if ($onWindows -and $Clang) {
    foreach ($v in "SAFEC_HOME", "SAFEC_CLANG", "SAFEC_CLANGXX") {
        [Environment]::SetEnvironmentVariable($v, [Environment]::GetEnvironmentVariable($v, "User"), "Process")
    }
    $env:Path = [Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + $userPath
    Push-Location $work
    # cmd: Windows PowerShell turns a program's stderr into errors
    $out = cmd /c "safeguard new hello 2>&1 && cd hello && safeguard run 2>&1"
    Check "safeguard new, run" ($LASTEXITCODE -eq 0 -and "$out" -match "Hello from hello!") ($out -join "`n")
    Pop-Location
}

# -- std sections, and the two other documented ways to run the script
$p = Join-Path $work "some"
$r = Run { & $Installer -Prefix $p -Std core,collections -SkipEnv }
Check "-Std core,collections" (-not $r.Threw -and (Units $p) -eq "collections core") "$($r.Out)`n$(Units $p)"
$r = Run { & $Installer -Prefix $p -Std +ml,gui -SkipEnv }
Check "-Std +ml,gui adds them" (-not $r.Threw -and (Units $p) -eq "collections core gui ml") "$($r.Out)`n$(Units $p)"
Push-Location $work
$r = Run { & $Installer -Prefix sub/relative -Std core -SkipEnv }
Pop-Location
Check "-Prefix relative/dir is made absolute" (-not $r.Threw -and $r.Out -match "SAFEC_HOME +$([regex]::Escape((Join-Path $work 'sub')))" -and (Units "$work/sub/relative") -eq "core") $r.Out
$text = [IO.File]::ReadAllText($Installer)
$p = Join-Path $work "block"
$r = Run { & ([scriptblock]::Create($text)) -Prefix $p -Version $tag -Std core -SkipEnv }
Check "& ([scriptblock]::Create((irm ...))) -Version $tag" (-not $r.Threw -and (Units $p) -eq "core") $r.Out

# -- Errors: reported, nothing installed, and the session goes on
$p = Join-Path $work "none"
$env:TEST_BAD_SUMS = "1"
$r = Run { & $Installer -Prefix $p -SkipEnv }
$env:TEST_BAD_SUMS = ""
Check "a wrong checksum stops the install" ($r.Threw -and $r.Out -match "Checksum mismatch" -and -not (Test-Path $p)) $r.Out
$r = Run { & $Installer -Prefix $p -Std nosuchsection -SkipEnv }
Check "an unknown section stops it" ($r.Threw -and $r.Out -match "No std section 'nosuchsection'" -and -not (Test-Path $p)) $r.Out
$r = Run { & $Installer -Prefix $p -Version v0.0.0-none -SkipEnv }
Check "an unknown version stops it" ($r.Threw -and -not (Test-Path $p)) $r.Out

# A child process each: 'exit' would end it before 'still here' (irm | iex),
# and -File must report failure to its caller.
$exe = (Get-Process -Id $PID).Path
$env:TEST_INSTALLER = $Installer
$arch = $env:PROCESSOR_ARCHITECTURE; $env:PROCESSOR_ARCHITECTURE = "none"
$ErrorActionPreference = "Continue"
# (no double quotes in the command: Windows PowerShell drops them)
$out = & $exe -NoProfile -Command "try { Invoke-Expression ([IO.File]::ReadAllText(`$env:TEST_INSTALLER)) } catch {}; 'still here'"
Check "an error under 'irm | iex' leaves the terminal open" ("$out" -match "No prebuilt release" -and "$out" -match "still here") "$out"
& $exe -NoProfile -ExecutionPolicy Bypass -File $Installer *> $null
Check "an error from 'powershell -File' is a failure exit code" ($LASTEXITCODE -ne 0)
$env:PROCESSOR_ARCHITECTURE = $arch

Remove-Item -Recurse -Force $work -ErrorAction SilentlyContinue
if ($failed) { Write-Host "$failed check(s) failed"; exit 1 }
Write-Host "All install.ps1 checks passed"
exit 0
