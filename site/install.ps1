<#
Installs the Kani CLI on Windows for the current user. It needs no administrator rights and uses only
%LOCALAPPDATA%\Kani (the program, its models and a kani.cmd launcher in %LOCALAPPDATA%\Kani\bin).

  irm https://kani.kelus.org/install.ps1 | iex
  & ([scriptblock]::Create((irm https://kani.kelus.org/install.ps1))) -WithCide

Options: -WithCide       also download Cide, the coding model (307 MB more)
         -NoModels       install the program only
         -NoModifyPath   never change your user PATH
Run it again to update. Downloads are checked against SHA-256 sums before use.
Works in Windows PowerShell 5.1 (built into Windows 10 and 11) and PowerShell 7. Needs Node.js 22 or newer.
#>
param(
  [switch]$WithCide,
  [switch]$NoModels,
  [switch]$NoModifyPath
)

function Install-KaniCli {
  param([switch]$WithCide, [switch]$NoModels, [switch]$NoModifyPath)

  $ErrorActionPreference = 'Stop'
  $ProgressPreference = 'SilentlyContinue'  # Windows PowerShell 5.1 downloads far slower with the progress bar on
  $Version = '0.20.0'
  $Sha256 = '0b9a98e3e641ee167cd99ccf28bf87d7805ccf20a2edb2ce56a5a46a2f63fe92'
  $Repository = 'https://github.com/KelusIDE/KelusModelB1'
  $Url = if ($env:KANI_CLI_URL) { $env:KANI_CLI_URL } else { "$Repository/releases/download/cli-v$Version/kani-cli-$Version.tar.gz" }
  $LocalData = if ($env:LOCALAPPDATA) { $env:LOCALAPPDATA } else { Join-Path $HOME 'AppData\Local' }
  $KaniHome = if ($env:KANI_HOME) { $env:KANI_HOME } else { Join-Path $LocalData 'Kani' }
  $BinDir = if ($env:KANI_BIN_DIR) { $env:KANI_BIN_DIR } else { Join-Path $KaniHome 'bin' }

  $models = @()
  if (-not $NoModels) { $models += 'latest'; if ($WithCide) { $models += 'cide' } }

  if (-not (Get-Command node -ErrorAction SilentlyContinue)) {
    throw 'needs Node.js 22 or newer. Get it from https://nodejs.org, then run this again.'
  }
  $major = [int](& node -p "process.versions.node.split('.')[0]")
  if ($major -lt 22) {
    throw "needs Node.js 22 or newer, and you have $(& node --version). Update it from https://nodejs.org, then run this again."
  }
  if (-not (Get-Command tar -ErrorAction SilentlyContinue)) {
    throw 'needs tar.exe, which comes with Windows 10 (version 1803) and newer.'
  }

  $temporary = Join-Path ([IO.Path]::GetTempPath()) ("kani-install-" + [guid]::NewGuid().ToString('N'))
  New-Item -ItemType Directory -Path $temporary | Out-Null
  try {
    Write-Host "Downloading Kani CLI $Version..."
    $archive = Join-Path $temporary 'kani-cli.tar.gz'
    try {
      if ($Url -like 'file://*') { Copy-Item -LiteralPath ([Uri]$Url).LocalPath -Destination $archive }
      else {
        # Windows PowerShell 5.1 may not offer TLS 1.2 by default; GitHub needs it. Nothing older is turned on.
        [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
        Invoke-WebRequest -Uri $Url -OutFile $archive -UseBasicParsing
      }
    } catch { throw "could not download $Url" }
    if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant() -ne $Sha256) {
      throw 'the download failed its checksum, so nothing was installed.'
    }

    New-Item -ItemType Directory -Force -Path $KaniHome, $BinDir | Out-Null
    $target = Join-Path $KaniHome "cli-$Version"
    $staged = Join-Path $KaniHome ".cli-$Version.$PID"
    if (Test-Path -LiteralPath $staged) { Remove-Item -LiteralPath $staged -Recurse -Force }
    New-Item -ItemType Directory -Path $staged | Out-Null
    & tar -xzf $archive -C $staged
    if ($LASTEXITCODE -ne 0) { Remove-Item -LiteralPath $staged -Recurse -Force; throw 'could not unpack the download.' }

    # Models are large and their names are pinned by checksum, so an update keeps the ones already here.
    $installed = @(Get-ChildItem -LiteralPath $KaniHome -Directory -Filter 'cli-*' | Sort-Object LastWriteTime -Descending)
    foreach ($old in $installed) {
      $site = Join-Path $old.FullName 'site'
      if (-not (Test-Path -LiteralPath $site)) { continue }
      foreach ($weights in Get-ChildItem -LiteralPath $site -Recurse -File -Filter 'b1.bin') {
        $keep = Join-Path $staged $weights.FullName.Substring($old.FullName.Length).TrimStart('\', '/')
        if ((Test-Path -LiteralPath $keep) -or -not (Test-Path -LiteralPath (Split-Path -Parent $keep))) { continue }
        try { New-Item -ItemType HardLink -Path $keep -Target $weights.FullName | Out-Null }
        catch { Copy-Item -LiteralPath $weights.FullName -Destination $keep }
      }
    }

    try {
      if (Test-Path -LiteralPath $target) { Remove-Item -LiteralPath $target -Recurse -Force }
      Move-Item -LiteralPath $staged -Destination $target
    } catch {
      Remove-Item -LiteralPath $staged -Recurse -Force -ErrorAction SilentlyContinue
      throw 'could not replace the installed copy. Close any open kani windows, then run this again.'
    }
    foreach ($old in $installed) {
      if ($old.FullName -ne $target -and (Test-Path -LiteralPath $old.FullName)) { Remove-Item -LiteralPath $old.FullName -Recurse -Force }
    }

    # A .cmd launcher, not a symlink (those need administrator rights or Developer Mode) and not a .ps1 (the default
    # execution policy blocks scripts). In the usual layout it points at ..\cli-VERSION from its own folder (%~dp0), so
    # a user name with accents or spaces never has to be written into the file; cmd.exe reads .cmd files in the OEM code page.
    $kani = Join-Path $BinDir 'kani.cmd'
    $script = (Join-Path $target 'cli\kani.mjs').Replace('%', '%%')
    if ((Split-Path -Parent $BinDir).TrimEnd('\') -eq $KaniHome.TrimEnd('\')) { $script = "%~dp0..\cli-$Version\cli\kani.mjs" }
    try { $encoding = [Text.Encoding]::GetEncoding([Globalization.CultureInfo]::CurrentCulture.TextInfo.OEMCodePage) }
    catch { $encoding = New-Object Text.UTF8Encoding($false) }
    [IO.File]::WriteAllText($kani, "@echo off`r`nnode `"$script`" %*`r`n", $encoding)

    foreach ($model in $models) {
      $size = '307 MB'
      Write-Host "Downloading the $model model (about $size). This only happens once..."
      & node (Join-Path $target 'model-host\download.mjs') $model
      if ($LASTEXITCODE -ne 0) { throw 'a model download failed. Run this installer again to continue.' }
    }

    $null = & node (Join-Path $target 'cli\kani.mjs') --version
    if ($LASTEXITCODE -ne 0) { throw 'the program was installed but will not start.' }
    if ($models.Count -gt 0) {
      $null = $null | & node (Join-Path $target 'cli\kani.mjs') 'what is 2 + 2'
      if ($LASTEXITCODE -ne 0) { throw 'the model did not load. Run this installer again.' }
    }
    Write-Host "Installed Kani CLI $Version."
  } finally {
    Remove-Item -LiteralPath $temporary -Recurse -Force -ErrorAction SilentlyContinue
  }

  $found = Get-Command kani -ErrorAction SilentlyContinue | Select-Object -First 1
  if ($found -and $found.Source -and $found.Source -ne $kani) { Write-Host "Note: another kani comes first on your PATH, at $($found.Source)." }
  $onPath = @($env:Path -split ';' | Where-Object { $_ -and $_.TrimEnd('\') -eq $BinDir.TrimEnd('\') }).Count -gt 0
  if ($onPath) { Write-Host 'Run: kani'; return }
  if ($NoModifyPath -or -not ($IsWindows -or $env:OS -eq 'Windows_NT')) {
    Write-Host 'Add this folder to your PATH, then open a new terminal:'
    Write-Host "  $BinDir"
    return
  }
  # Read and write the raw registry value so entries like %USERPROFILE%\bin stay unexpanded.
  $environment = (Get-Item -Path 'HKCU:').OpenSubKey('Environment', $true)
  try {
    $userPath = [string]$environment.GetValue('Path', '', [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames)
    $entries = @($userPath -split ';' | Where-Object { $_ })
    if (-not ($entries | Where-Object { $_.TrimEnd('\') -eq $BinDir.TrimEnd('\') })) {
      $kind = if ($userPath -match '%') { [Microsoft.Win32.RegistryValueKind]::ExpandString } else { [Microsoft.Win32.RegistryValueKind]::String }
      if ($environment.GetValueNames() -contains 'Path') { $kind = $environment.GetValueKind('Path') }
      $environment.SetValue('Path', ((@($BinDir) + $entries) -join ';'), $kind)
      # Setting and clearing a variable through .NET tells open programs (Explorer, new terminals) that PATH changed.
      [Environment]::SetEnvironmentVariable('KANI_INSTALL_REFRESH', '1', 'User')
      [Environment]::SetEnvironmentVariable('KANI_INSTALL_REFRESH', [NullString]::Value, 'User')
      Write-Host "Added $BinDir to your user PATH."
    }
  } finally { $environment.Close() }
  $env:Path = "$BinDir;$env:Path"
  Write-Host 'Run: kani (open a new terminal first if this one does not find it)'
}

try {
  Install-KaniCli -WithCide:$WithCide -NoModels:$NoModels -NoModifyPath:$NoModifyPath
} catch {
  Write-Host "kani install: $($_.Exception.Message)" -ForegroundColor Red
  # Run as a file (powershell -File install.ps1): fail with an exit code. Piped into iex: keep the window open.
  if ($MyInvocation.MyCommand.Path) { exit 1 }
}
