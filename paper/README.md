# MedAgentX conference paper

- `main.tex`: conference paper (IEEEtran `conference`). It covers the framework, the literature survey, the capability comparison and the evaluation protocol. If `generated/imaging_numbers.tex` exists, it also includes the imaging external-validation table.
- `main_full_results.tex`: results-paper draft for the extended version. It needs the benchmark runs before it will compile.
- `references.bib`: bibliography.
- `generated/`: tables and numbers written by `scripts/research/make_results.py`. Do not edit these files by hand.

## Build

```
tectonic main.tex          # or: pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## Where the numbers come from

- Imaging table: run `python scripts/research/eval_imaging.py`, then `python scripts/research/make_results.py`.
- Text-benchmark results are not reported in `main.tex`. Earlier drafts quoted 88.2% accuracy, an ECE of 0.0378, 0% hallucination and an 80.7% token reduction. None of these came from a valid experiment (the old runner scored every answer as correct), so they were removed.
