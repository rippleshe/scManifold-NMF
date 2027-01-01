$ErrorActionPreference="Stop"
Push-Location $PSScriptRoot
try {
    foreach ($target in @("main","supplement")) {
        pdflatex -interaction=nonstopmode -halt-on-error "$target.tex" > "$target.build.log"
        if ($LASTEXITCODE -ne 0) { throw "See $target.build.log" }
        bibtex $target > "$target.bib.log"
        if ($LASTEXITCODE -ne 0) { throw "See $target.bib.log" }
        foreach ($pass in 1,2) {
            pdflatex -interaction=nonstopmode -halt-on-error "$target.tex" > "$target.build.log"
            if ($LASTEXITCODE -ne 0) { throw "See $target.build.log" }
        }
    }
} finally {
    Pop-Location
}
