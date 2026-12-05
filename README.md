[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/lxlatsdkd/vibration-trend-classification/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/lxlatsdkd/vibration-trend-classification/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

# Vibration Trend Classification and Onset Estimation

A pure-Python classifier for the [Vibration Trend Classification and Onset Estimation](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) bounty: given an irregularly sampled vibration series, identify its underlying trend and estimate the start of any lasting or temporary change.

## Usage

```sh
python3 main.py
```

`main.py` reads every `*.in` file from `$MAKEFUN_INPUT_DIR` (default
`/input`) and writes a `*.out` file with the same stem to
`$MAKEFUN_OUTPUT_DIR` (default `/output`). Each input is one JSON line
with `timestamps` and `values` (equal length, 4–30000 readings).
Each output is one JSON line:

```json
{"label": "step_stable", "onset_time": 74.088}
```

`label` is one of `sustained_rise`, `step_stable`, `spike_recovery`,
`no_change`, `insufficient_data`. `onset_time` is a finite number for
the three change labels and `null` otherwise. Python 3.13, standard
library only, no network, deterministic.

## Method

1. **Active readings.** A reading counts as active when it is above both
   an absolute floor cutoff (0.15) and a fraction (0.25) of the local
   robust level (65th percentile of nearby readings). Inactive periods
   log low floor readings; isolated sensor glitches are removed by the
   median smoother.
2. **Rules A/B.** Fewer than 15 active readings, or an active span under
   14 days, is `insufficient_data` regardless of shape.
3. **Departure.** A 5-point running median tracks the baseline. The pre
   level is the trimmed median of the first 15% of the span (extended to
   25% when the early stretch is sparse); the noise scale is a one-sided
   (lower-half) robust sigma of the same window, so a restart transient
   cannot inflate it. A departure is a sustained excursion above
   `pre + max(2.5 sigma, 15% of pre)`.
4. **Classification.** A departure that returns to baseline is a
   `spike_recovery` (unless it is a restart transient, a start
   transient, or recurring operating levels at a similar height). One
   that stays elevated is a `step_stable` or a `sustained_rise`, told
   apart by transition duration and whether the level keeps rising
   after the transition. A confirmed change needs >=6 readings spanning
   >=10 days before the onset and >=7 readings spanning >=14 days
   after it. An unconfirmed departure only at the very end (2–5
   elevated readings, under 7 days) is `insufficient_data` (rule C).
5. **Onset.** The midpoint between the last pre-departure active reading
   and the first departure active reading; for a rise it is refined by a
   Theil–Sen fit to the rising stretch, which recovers the start of a
   slow rise that crosses the departure threshold days late.

## Tests

The kit's 8 development examples pass 8/8 under the kit's own checker
(`examples/reference/checker/main.ts`):

| case | expected | got | onset |
|------|----------|-----|-------|
| dev-1 | sustained_rise | sustained_rise | 41.27 (ref 42.09) |
| dev-2 | no_change | no_change | — |
| dev-3 | insufficient_data | insufficient_data | — |
| dev-4 | step_stable | step_stable | 74.088 (exact) |
| dev-5 | no_change | no_change | — |
| dev-6 | step_stable | step_stable | 50.39 (ref 50.99) |
| dev-7 | spike_recovery | spike_recovery | 38.71 (ref 38.99) |
| dev-8 | no_change | no_change | — |

A synthetic suite (flat, rises, steps, steps with overshoot, spikes,
restart transients, weekly cycles, sparse/insufficient series; 33
cases across 3 seeds each) passes 30/33. The 3 misses are boundary
cases: an 18% step whose onset lands 4.5 days late (tolerance 4 days)
and two 3-day, 35% spikes that contain only 1–2 active readings, which
no median-based detector can separate from a glitch.

## License

MIT. See [LICENSE](LICENSE).
