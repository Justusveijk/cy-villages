# Report v1

`cy-villages-report-v1.pdf` is the first draft of the write-up (27 December 2026, updated 28 December with the transfer curve, the village shape and the first mass ratio). It has not been reviewed yet.

- `report_v1.typ`, `refs.yml`: the text and the references.
- `make_figures.py`: draws the figures from the logs.
- `build.py`: runs both and writes the PDF. Needs `pip install typst matplotlib pandas numpy`.

`data/` holds extracts of logs that are not on `main` yet:

| File | Source |
|---|---|
| `family24_curves.csv`, `family24_zeroshot.csv`, `family24_final.csv` | `family24/results/kaggle_compare.log` and `summary_compare.txt` (PR 7) |
| `classical_bicubic.csv` | `research-log/2026-12-24` and `2026-12-25`, bicubic k = 2 and k = 3 logs (PR 1) |
| `transfer_curve.csv` | all transfers from `transfer/results/kaggle_curve.log`, read with `transfer/analyse.py` (PR 9) |

The direction-test numbers in figure 5 come from `research-log/2026-12-18/test.txt` and `2026-12-27/test_n120k.txt` (PR 1). The mass-ratio table comes from `yukawa/results/paired.txt` and `paired_repair.txt` (PR 10).
