# Thesis defense workspace

This directory contains the working material for the master's thesis defense.

## Files to edit

- `Hannemann_MSc_Defense_Working.pptx`: current editable slide deck
- `defense_preparation.md`: timing, transitions, and prepared answers
- `.build/build_defense_deck.mjs`: source used to generate the current deck
- `assets/`: source and rendered assets used by the deck builder

The numbered PPTX files under `output/`, rendered slide images, validation
receipts, and temporary chart workbooks are local build artifacts and are not
versioned.

## Laptop setup

For a fresh checkout:

```powershell
git clone https://github.com/nielshannemann/ambient-thesis-evaluation.git
cd ambient-thesis-evaluation
git switch --track origin/defense-preparation
```

For an existing checkout:

```powershell
git fetch origin
git switch defense-preparation
git pull --ff-only
```

Open `defense/Hannemann_MSc_Defense_Working.pptx` in PowerPoint. Editing the
PPTX manually does not require Python, Node.js, or the thesis experiment
environment.

## Saving work

```powershell
git status
git add defense/Hannemann_MSc_Defense_Working.pptx defense/defense_preparation.md
git commit -m "Update defense slides"
git push
```

Commit source or asset changes as well when the deck is regenerated. The deck
builder uses the Codex presentation runtime; set `SKILL_DIR` and
`RUNTIME_PYTHON` explicitly if their automatically derived locations differ on
another machine.
