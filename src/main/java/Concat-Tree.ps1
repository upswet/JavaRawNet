<#
.SYNOPSIS
    Dumps directory tree and file contents into one or more text files.
.DESCRIPTION
    Works on PowerShell 5.1 (.NET Framework) and PowerShell 7+ (.NET).
    The script file itself is pure ASCII -> no BOM / charset issues.
.PARAMETER Path
    Root directory to scan.
.PARAMETER Extensions
    File extensions to include (with or without leading dot).
.PARAMETER Output
    Output file path. When splitting is enabled, part files are named
    "<name>.partNNN<ext>" in the same directory.
.PARAMETER Encoding
    UTF8 (default, no BOM) | UTF8-BOM | UTF16 | UTF32 | ASCII | Windows-1251 | cp1251 | ...
.PARAMETER MaxSizeMB
    Max size of one output part in MB. 0 = no split (single file).
    Fractional values allowed, e.g. 0.5 = 512 KB.
.EXAMPLE
    .\Concat-Tree.ps1 -Path "C:\Project" -Extensions ".md",".java" -Output "dump.txt"
.EXAMPLE
    .\Concat-Tree.ps1 -Path "C:\Project" -MaxSizeMB 5 -Output "dump.txt"
.EXAMPLE
    .\Concat-Tree.ps1 -Path "C:\Project" -MaxSizeMB 0.5 -Encoding UTF8-BOM -Output "dump.txt"
#>
param(
    [Parameter(Mandatory=$true)]
    [string]$Path,

    [string[]]$Extensions = @(".txt",".ps1",".md",".json",".xml",".cs",".js",".py",".java"),

    [string]$Output = ".\structure_dump.txt",

    [string]$Encoding = "UTF8",

    [double]$MaxSizeMB = 0
)

if (-not (Test-Path -LiteralPath $Path -PathType Container)) {
    Write-Error "Directory not found: $Path"
    return
}
if ($MaxSizeMB -lt 0) {
    Write-Error "-MaxSizeMB must be >= 0"
    return
}

$Path   = (Resolve-Path -LiteralPath $Path).Path
$Output = [System.IO.Path]::GetFullPath($Output)

$Extensions = $Extensions | ForEach-Object {
    if ($_ -notmatch '^\.') { ".$_" } else { $_ }
} | ForEach-Object { $_.ToLower() }

$outputDir = Split-Path -Parent $Output
if ($outputDir -and -not (Test-Path $outputDir)) {
    New-Item -ItemType Directory -Path $outputDir -Force | Out-Null
}

# ---- resolve output encoding (works on PS 5.1 and PS 7) ----
$encObj = $null
switch -Regex ($Encoding.ToUpperInvariant()) {
    '^UTF-?8-?BOM$'       { $encObj = [System.Text.UTF8Encoding]::new($true);  break }
    '^UTF-?8$'            { $encObj = [System.Text.UTF8Encoding]::new($false); break }
    '^(UTF-?16|UNICODE)$' { $encObj = [System.Text.Encoding]::Unicode; break }
    '^UTF-?32$'           { $encObj = [System.Text.Encoding]::UTF32;   break }
    '^ASCII$'             { $encObj = [System.Text.Encoding]::ASCII;   break }
    default {
        $providerType = [System.Type]::GetType(
            'System.Text.CodePagesEncodingProvider, System.Text.Encoding.CodePages')
        if ($providerType) {
            try { [System.Text.Encoding]::RegisterProvider($providerType::Instance) } catch { }
        }
        try {
            $encObj = [System.Text.Encoding]::GetEncoding($Encoding)
        } catch {
            Write-Error "Unsupported encoding: $Encoding"
            return
        }
    }
}

$maxBytes = [long][math]::Floor($MaxSizeMB * 1MB)

# ---- state ----
$state = [pscustomobject]@{
    BasePath = $Output
    Encoding = $encObj
    Writer   = $null
    Index    = 0
    Size     = [long]0
    MaxBytes = $maxBytes
    Parts    = [System.Collections.Generic.List[string]]::new()
}

function Get-PartPath {
    param([string]$BasePath, [int]$Index)
    if ($state.MaxBytes -le 0) { return $BasePath }
    $dir  = Split-Path -Parent $BasePath
    $name = [System.IO.Path]::GetFileNameWithoutExtension($BasePath)
    $ext  = [System.IO.Path]::GetExtension($BasePath)
    $leaf = "{0}.part{1:D3}{2}" -f $name, $Index, $ext
    if ($dir) { return (Join-Path $dir $leaf) }
    return $leaf
}

function Open-Part {
    if ($state.Writer) {
        try { $state.Writer.Flush(); $state.Writer.Close(); $state.Writer.Dispose() } catch { }
        $state.Writer = $null
    }
    $state.Index++
    $partPath = Get-PartPath -BasePath $state.BasePath -Index $state.Index
    $state.Parts.Add($partPath)

    $state.Writer = [System.IO.StreamWriter]::new($partPath, $false, $state.Encoding)
    $state.Writer.NewLine = "`r`n"

    $w = $state.Writer
    $w.WriteLine("=" * 80)
    if ($state.MaxBytes -gt 0) {
        $w.WriteLine("PART $($state.Index)  (max part size: $MaxSizeMB MB)")
    } else {
        $w.WriteLine("FULL DUMP")
    }
    $w.WriteLine("Source: $Path")
    $w.WriteLine("Date: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')")
    $w.WriteLine("Extensions: $($Extensions -join ', ')")
    $w.WriteLine("=" * 80)
    $w.WriteLine()

    # accurate size after flush (includes BOM if any)
    $w.Flush()
    $state.Size = $w.BaseStream.Position
}

function Write-Line {
    param([string]$Line)
    $full = $Line + "`r`n"
    $bytes = $state.Encoding.GetByteCount($full)
    if ($state.MaxBytes -gt 0 -and $state.Size -gt 0 -and ($state.Size + $bytes) -gt $state.MaxBytes) {
        Open-Part
    }
    $state.Writer.Write($full)
    $state.Size += $bytes
}

function Write-Block {
    param([string]$Text)
    if ($Text -notmatch '[\r\n]$') { $Text += "`r`n" }
    $bytes = $state.Encoding.GetByteCount($Text)

    if ($state.MaxBytes -le 0 -or ($state.Size + $bytes) -le $state.MaxBytes) {
        $state.Writer.Write($Text)
        $state.Size += $bytes
        return
    }

    # Doesn't fit -> split by lines (covers the "one huge file" case)
    $lines = $Text -split "`r?`n"
    if ($lines.Count -gt 0 -and $lines[-1] -eq '') {
        if ($lines.Count -eq 1) { $lines = @('') }
        else { $lines = $lines[0..($lines.Count - 2)] }
    }
    foreach ($ln in $lines) {
        Write-Line -Line $ln
    }
}

try {
    Open-Part

    # ---------- 1. TREE ----------
    Write-Line ("=" * 80)
    Write-Line "DIRECTORY STRUCTURE: $Path"
    Write-Line "Date: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
    Write-Line "Extensions: $($Extensions -join ', ')"
    Write-Line ("=" * 80)
    Write-Line ""

    Get-ChildItem -LiteralPath $Path -Recurse -Force -ErrorAction SilentlyContinue |
        Sort-Object FullName |
        ForEach-Object {
            $rel = $_.FullName.Substring($Path.Length).TrimStart('\')
            if ($_.PSIsContainer) {
                Write-Line "[DIR ] $rel\"
            } else {
                Write-Line "[FILE] $rel  ($($_.Length) bytes)"
            }
        }

    Write-Line ""
    Write-Line ("=" * 80)
    Write-Line "FILE CONTENTS"
    Write-Line ("=" * 80)
    Write-Line ""

    # ---------- 2. FILE CONTENTS ----------
    $files = Get-ChildItem -LiteralPath $Path -Recurse -File -Force -ErrorAction SilentlyContinue |
        Where-Object {
            $_.FullName -ne $Output -and
            ($_.Extension.ToLower() -in $Extensions)
        } |
        Sort-Object FullName

    $total = $files.Count
    $i = 0

    foreach ($f in $files) {
        $i++
        $rel = $f.FullName.Substring($Path.Length).TrimStart('\')

        Write-Line ("-" * 80)
        Write-Line "### FILE [$i/$total]: $rel"
        Write-Line "### Size: $($f.Length) bytes | Modified: $($f.LastWriteTime.ToString('yyyy-MM-dd HH:mm:ss'))"
        Write-Line ("-" * 80)

        try {
            $content = [System.IO.File]::ReadAllText($f.FullName, [System.Text.Encoding]::UTF8)
            # normalize newlines for consistent byte counting
            $content = $content -replace "`r`n", "`n"
            $content = $content -replace "`r", "`n"
            $content = $content -replace "`n", "`r`n"
            Write-Block $content
        }
        catch {
            Write-Line "[READ ERROR: $($_.Exception.Message)]"
        }

        Write-Line ""
        Write-Line ""
    }

    Write-Line ("=" * 80)
    Write-Line "TOTAL FILES: $total"
    Write-Line ("=" * 80)
}
finally {
    if ($state.Writer) {
        try { $state.Writer.Flush(); $state.Writer.Close(); $state.Writer.Dispose() } catch { }
    }
}

# ---- report ----
if ($state.Parts.Count -eq 1 -and $state.MaxBytes -gt 0) {
    # Only one part was produced despite MaxSizeMB -> give it the clean name.
    $single = $state.Parts[0]
    if ($single -ne $state.BasePath) {
        if (Test-Path -LiteralPath $state.BasePath) {
            Remove-Item -LiteralPath $state.BasePath -Force -ErrorAction SilentlyContinue
        }
        try {
            Move-Item -LiteralPath $single -Destination $state.BasePath -Force
            $state.Parts[0] = $state.BasePath
        } catch {
            Write-Warning "Could not rename part to '$($state.BasePath)': $($_.Exception.Message)"
        }
    }
}

Write-Host ("Done. Parts: {0}" -f $state.Parts.Count) -ForegroundColor Green
foreach ($p in $state.Parts) {
    if (Test-Path -LiteralPath $p) {
        $len = (Get-Item -LiteralPath $p).Length
        Write-Host ("  {0}  ({1:N0} bytes)" -f $p, $len)
    }
}