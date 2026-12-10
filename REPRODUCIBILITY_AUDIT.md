# Reproducibility audit and corrected analysis

## Post-publication corrections (December 2026)

The article was published as O. El Allam and M. Hamlich, *Physiol. Meas.*
**47** (2026) 105021, <https://doi.org/10.1088/1361-6579/aeb3c6>. A check of
this repository against the published article found the code issues below.
The article itself is unchanged; this section records what was wrong, which
published results each issue touches, and what the code does now.

| # | Issue | Published results affected | Fix |
|---|---|---|---|
| 1 | Chapman signals were read as raw ADC integers (`loadmat(...)['val']`), while PTB-XL is read in mV with `wfdb.rdsamp`. Chapman headers store 1000 ADC units per mV, so the PTB-XL model received Chapman signals about 1000× too large. | PTB-XL→Chapman shift experiment: Section 5.6, Table 9, Figure 7, and the 94.3% → 45.5% macro-class-coverage figure. In-distribution Chapman results are not affected by the scale, because that model uses Chapman's own normalisation. | Chapman signals are converted to mV with each header's ADC gain and baseline, and put in standard lead order. The shift cell now refuses to run if the Chapman/PTB-XL signal scale ratio is outside 0.2–5. |
| 2 | The SNOMED map sent 164934002 (T-wave abnormal, 1,876 records) and 426761007 (supraventricular tachycardia, 587 records) to class 0 'Normal', which is the sinus-rhythm class. As a result 32.7% of AF records also carried the 'Normal' label. Table A1 lists only part of the map, so this was not visible in the article. | Chapman label statistics (41.6% multi-label, 1.58 labels per record, Figure 2 and its 72–78% co-occurrence statement); the descriptive Chapman 'Normal' class; the NORM↔Normal pairing in the shift experiment. Because the retained cohort and splits change, all Chapman numbers move somewhat. The FNR-controlled classes (AF, CD, PAC_PVC, ST, Other) keep their definitions. | Both codes are left unmapped, like T-wave inversion (59931005) already was. The notebook prints the share of AF records also labelled 'Normal' and warns if it exceeds 5%. |
| 3 | Chapman-Shaoxing was downloaded by a Kaggle search that used the first dataset with at least 100 WFDB headers, so the data source was not fixed. The article's data-availability DOI (10.13026/wgex-er52) points to the 45,152-record arrhythmia database; the 10,247 records used match the Chapman-Shaoxing subset of the PhysioNet/CinC Challenge 2021 training data. | Reproducibility of all Chapman results. | The source is now pinned. By default the notebook downloads the copy used for the article, Kaggle dataset `erarayamorenzomuten/chapmanshaoxing-12lead-ecg-database` (folder `WFDB_ChapmanShaoxing`, one zip). Set `CHAPMAN_SOURCE = 'physionet'` to use `challenge-2021/1.0.3/training/chapman_shaoxing` instead (no account needed, but much slower). Either way the notebook checks that 10,247 records are present and prints a SHA-256 fingerprint of the record list. Labels may differ slightly between the two copies. |
| 4 | The code-availability statement says stored probabilities are enough to rerun the calibration analysis, but no probabilities were saved or included. | Calibration-only reproduction. | Section 5.1 of the notebook saves all calibration/test probabilities and labels to a `.npz` file. `scripts/reproduce_from_probabilities.py` reruns the exact-binomial analysis from that file with the `crc` package, without training or raw ECGs. |
| 5 | Two latent crashes: the final target-sweep figure read a key the sweep never stores (`macro_class_coverage`), and the safeguard step raised an error when a class fell back to include-always. | None; both would only stop a full rerun. | Both fixed. |

Not affected: the exact-binomial method and its family-wise guarantee, and the
PTB-XL analysis (Tables 4, 5, 7, 8, 10, 11 and Figures 1, 3, 5, 6, 8). A
retraining run can still move PTB-XL numbers slightly through GPU
non-determinism. The `crc` package now matches the notebook implementation
(identical thresholds in randomised cross-checks), including the legacy
feasibility gate for fewer than 30 calibration positives.

For transparency: without the conservative safeguard, the exact-binomial
thresholds alone meet 8/9 targets in the published run (9/9 in the December
rerun below) (Chapman ST test FNR
5.7%, 12/211, against a 5% target); see
`results/exact_binomial_rcps_results_20260712_1459.json`. This is not an
error, since the guarantee concerns the true FNR at 99.4% confidence per
class, but it is not shown in the article, whose Table 7 covers PTB-XL only.

### Published vs rerun (10 December 2026)

Full rerun of the corrected notebook on Colab (T4 GPU), with Chapman-Shaoxing
from the pinned Kaggle copy used for the article. The models were retrained,
so PTB-XL numbers also move slightly through training variation. Section 18 of
the notebook produced this table; the model probabilities of this run are in
`results/` (`probabilities_<stamp>.npz`).

**Summary.** The main results are reproduced: the guarded exact-binomial
method meets 9/9 FNR targets with 9/9 non-vacuous guarantees, and the minimal
exact-binomial thresholds now also meet 9/9. The shift experiment changes
materially: macro class coverage falls from 94.3% to 83.4%, not to 45.5%, and
both FNR-controlled classes meet their targets under shift (CD 9.9% against
10%, STTC 4.0% against 5%). The remaining drop is driven by NORM (FNR 36.0%),
whose definition differs between the datasets (PTB-XL: normal ECG; Chapman:
sinus rhythm), and by higher false-positive rates. Section 5.6, Table 9,
Figure 7 and the corresponding abstract sentence of the article therefore
overstate the effect of the shift.

| Quantity | Published | Rerun |
|---|---:|---:|
| PTB-XL CD FNR | 6.4% | 7.4% |
| PTB-XL HYP FNR | 9.3% | 8.6% |
| PTB-XL MI FNR | 0.0% | 0.1% |
| PTB-XL NORM FNR | 11.9% | 12.1% |
| PTB-XL STTC FNR | 1.0% | 0.5% |
| PTB-XL CD FPR | 38.8% | 42.2% |
| PTB-XL HYP FPR | 28.1% | 30.5% |
| PTB-XL MI FPR | 80.3% | 74.3% |
| PTB-XL NORM FPR | 10.8% | 12.3% |
| PTB-XL STTC FPR | 68.0% | 74.6% |
| PTB-XL macro class coverage | 94.3% | 94.3% |
| PTB-XL mean set size | 2.93 | 2.99 |
| Chapman Normal FNR | 11.2% | 11.3% |
| Chapman AF FNR | 0.3% | 0.0% |
| Chapman CD FNR | 0.6% | 0.0% |
| Chapman PAC_PVC FNR | 1.2% | 2.6% |
| Chapman ST FNR | 0.5% | 0.4% |
| Chapman Other FNR | 11.6% | 8.3% |
| Chapman Normal FPR | 8.1% | 0.3% |
| Chapman AF FPR | 14.2% | 19.2% |
| Chapman CD FPR | 64.3% | 79.9% |
| Chapman PAC_PVC FPR | 93.8% | 89.6% |
| Chapman ST FPR | 95.4% | 98.1% |
| Chapman Other FPR | 50.4% | 47.0% |
| Chapman macro class coverage | 95.8% | 96.2% |
| Chapman mean set size | 4.26 | 4.31 |
| PTB-XL→Chapman shift CD FNR | 28.2% | 9.9% |
| PTB-XL→Chapman shift STTC FNR | 36.0% | 4.0% |
| PTB-XL→Chapman shift NORM FNR | 99.2% | 36.0% |
| PTB-XL→Chapman shift CD FPR | 9.0% | 38.6% |
| PTB-XL→Chapman shift STTC FPR | 25.9% | 74.3% |
| PTB-XL→Chapman shift NORM FPR | 0.0% | 11.2% |
| PTB-XL→Chapman shift macro class coverage | 45.5% | 83.4% |
| PTB-XL→Chapman shift mean set size | 0.47 | 1.72 |
| Targets met, guarded exact-binomial (of 9) | 9 | 9 |
| Non-vacuous guarantees (of 9) | 9 | 9 |
| Targets met, minimal exact-binomial (of 9) | 8 | 9 |
| Targets met, uniform standard CP (of 9) | 5 | 3 |
| Chapman retained records | 10199 | 9784 |
| Chapman multi-label records | 41.6% | 38.8% |
| Chapman labels per record | 1.58 | 1.51 |

## Why the repository changed (July 2026 audit)

A final post-acceptance audit identified that the submitted Hoeffding implementation used

```python
alpha_effective = max(0.005, alpha - epsilon)
```

When `alpha - epsilon < 0.005`, the floor creates a conservative empirical threshold, but the stated Hoeffding argument no longer proves `FNR <= alpha`. The earlier repository also required corrections to PTB-XL patient grouping, normalization scope, cross-site preprocessing, coverage terminology and co-occurrence integer accumulation.

## Corrected primary calibration

The corrected method uses one-sided exact binomial upper confidence bounds for the binary calibration false-negative count. A threshold is accepted only when its upper bound is below the class target. The nine FNR-controlled classes use Bonferroni failure probability `0.05/9` for simultaneous 95% family-wise control.

The primary operating point uses a conservative safeguard: `lambda_final = max(lambda_exact, lambda_legacy)`. Because larger lambda values include more labels, they cannot increase FNR. All guard values are obtained from calibration data; test labels are not used for threshold choice.

## Corrected headline

- Proposed guarded exact-binomial RCPS: 9/9 empirical targets, 9/9 non-vacuous simultaneous guarantees.
- Uniform Standard CP: 5/9 targets.
- PTB-XL: 4/4 proposed versus 1/4 uniform Standard CP.
- Chapman: 5/5 proposed versus 4/5 uniform Standard CP.

## Other corrections

- PTB-XL uses patient-disjoint partitions.
- Normalization parameters come from the fitting partition only.
- PTB-XL fitting statistics are used for PTB-XL→Chapman shift preprocessing.
- Co-occurrence matrix multiplication casts labels to `int64` first.
- `marginal_coverage` is labelled as macro class coverage.
- The shift experiment is interpreted as combined covariate and label-definition shift.
- The old Hoeffding method remains available only as `LegacyHoeffdingCRC` for audit and ablation.

## Limitations retained in the corrected paper

The guarded method can produce large sets and high FPR, especially on Chapman. The statistical guarantee is in-distribution and exchangeability-dependent; it does not establish cross-hospital robustness or clinical deployment readiness. The 23-subclass experiment is retained as a stress-test audit and should not be conflated with the nine primary exact-binomial superclass guarantees.
