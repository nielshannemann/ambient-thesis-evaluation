# Master's thesis workspace

This directory contains the editable LaTeX source and the current compiled
version of the master's thesis.

## Main files

- `main.tex`: document entry point
- `sections/`: abstract and thesis chapters
- `bibliography/bibliography.bib`: cited literature
- `figures/`: TikZ and figure wrapper sources
- `graphics/`: rendered figures used by the document
- `tables/`: standalone table sources
- `main.pdf`: current compiled thesis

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

Pull before editing, then commit both source changes and the rebuilt PDF:

```powershell
git pull --ff-only
git add thesis
git commit -m "Update thesis"
git push
```

Work on the `defense-preparation` branch so that the frozen submission state on
`main` remains unchanged.
