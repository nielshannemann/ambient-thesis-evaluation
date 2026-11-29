# Master's thesis workspace

This directory contains the editable LaTeX source of the master's thesis.
Rebuild `main.pdf` locally to get the current version; the copy tracked in Git
is from an earlier revision and is not the submission copy.

## Main files

- `main.tex`: document entry point
- `sections/`: abstract and thesis chapters
- `bibliography/bibliography.bib`: cited literature
- `figures/`: TikZ and figure wrapper sources
- `graphics/`: rendered figures used by the document
- `tables/`: standalone table sources
- `main.pdf`: compiled thesis, updated locally by the build

Local review screenshots, temporary builds, LaTeX helper files, and recovery
copies are intentionally excluded from version control.

## Build

Install a LaTeX distribution that provides `latexmk`, `pdflatex`, and `biber`.
From the repository root, run:

```powershell
cd thesis
latexmk -pdf -interaction=nonstopmode -file-line-error main.tex
```

The bibliography uses `biblatex` with the `biber` backend. `latexmk` invokes
the required passes automatically. To remove generated helper files while
keeping `main.pdf`, run:

```powershell
latexmk -c
```

## Working across computers

Work on the `defense-preparation` branch so that the archived experiment
revision on `main` remains unchanged. Stage changed source files and figures
explicitly. Keep local review notes, build files, and the submission PDF out
of the public repository.
