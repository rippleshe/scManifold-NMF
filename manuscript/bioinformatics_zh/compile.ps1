# Compile Oxford Bioinformatics Chinese manuscript (main.pdf) and Supplementary Material (supplement.pdf)
$ErrorActionPreference = "Stop"
$dir = Split-Path -Parent $MyInvocation.MyCommand.Path
Push-Location $dir
try {
    foreach ($stem in @("main", "supplement")) {
        if (Test-Path "$stem.tex") {
            Write-Host "=== Compiling $stem.tex ===" -ForegroundColor Cyan
            xelatex -interaction=nonstopmode -halt-on-error "$stem.tex" | Out-Null
            if ((Select-String -Path "$stem.tex" -Pattern '\\bibliography\{' -Quiet) -and (Test-Path "$stem.aux")) {
                bibtex "$stem" | Out-Null
            }
            xelatex -interaction=nonstopmode -halt-on-error "$stem.tex" | Out-Null
            xelatex -interaction=nonstopmode -halt-on-error "$stem.tex" | Out-Null
            Remove-Item -Force -ErrorAction SilentlyContinue "$stem.aux", "$stem.bbl", "$stem.blg", "$stem.log", "$stem.out"
            Write-Host "[OK] Built $stem.pdf" -ForegroundColor Green
        }
    }
} finally {
    Pop-Location
}
