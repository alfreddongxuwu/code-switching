# Chinese–English code-switching in large language models

Six metrics compare 500 human sentences with 500 sentences from each of five models. The saved data support offline analysis.

[Examples](data/selected_examples.csv) · [Results](outputs/metric_comparisons/) · [Screening](outputs/analysis_input_audit/) · [Source corpus](https://github.com/lfang1/CodeSwitchingResearch/tree/80757512bc86c386302269f070b2a5e7fe57dfa2)

## Figures

1. [M-Index and I-Index](outputs/figures/metrics_01_02.pdf)
2. [Burstiness and Span Entropy](outputs/figures/metrics_03_04.pdf)
3. [English Span Length and Single-Word Span Ratio](outputs/figures/metrics_05_06.pdf)

## Reproduce

Use Python 3.12 for analysis and R with Cairo support for plotting. To redraw the figures from the included CSVs, run only the last command.

```sh
python -m pip install -r requirements-analysis.txt
python scripts/calculate_metrics.py
Rscript --vanilla scripts/plot_metric_pairs.R
```
