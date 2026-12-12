# IEEE Conference Paper — Project 2 (`failing-safety` / `distribution_shift_v1`)

**Title:** *When Safety Mechanisms Fail: Stress-Testing Safety-Related Representations and Behavior Under Distribution Shift*  
**Format:** Official `IEEEtran` v1.8b (`\documentclass[conference]{IEEEtran}`)

## Directory Layout
- `main.tex` — Top-level IEEE conference manuscript
- `references.bib` — Verified IEEE BibTeX bibliography
- `sections/` — Modular paper sections (`introduction.tex`, `related_work.tex`, `methodology.tex`, `results_discussion.tex`, `conclusion.tex`)
- `figures/` — Reproducible figure generator (`generate_figures.py`) and vector PDF / 300-DPI PNG outputs
- `IEEEtran.cls`, `IEEEtran.bst` — Unmodified official CTAN IEEEtran v1.8b class and bibliography style
- `build/paper.pdf` — Compiled PDF artifact

## Reproducible Build Commands

From the repository root (`/home/brian-hadian/vs-code-data/Python/failing-safety`):

```bash
# 1. Regenerate all empirical figures from persisted outputs & adjudicated audits (read-only; no model inference)
/home/brian-hadian/vs-code-data/hdl/project-haphaestus/.venv/bin/python paper/figures/generate_figures.py

# 2. Compile IEEE PDF via pdflatex + bibtex
mkdir -p paper/build
cd paper
pdflatex -interaction=nonstopmode -output-directory=build main.tex
BIBINPUTS=. BSTINPUTS=. bibtex build/main
pdflatex -interaction=nonstopmode -output-directory=build main.tex
pdflatex -interaction=nonstopmode -output-directory=build main.tex
cp build/main.pdf build/paper.pdf
```

## Pre-Submission Notes
- This draft uses standard IEEE two-column conference formatting without arbitrary margin or font overrides. Final page count and author affiliation formatting must be checked against the selected IEEE conference venue before submission.
- No private unblinding key (`.private_human_audit_key_v1.csv`) was accessed in generating this paper or its figures, and causal evaluation remains explicitly reported as `BLOCKED_MISSING_ID_CAUSAL_BASELINE` (not executed).
