#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads an irregularly sampled vibration series (JSON: timestamps, values)
and writes {"label": ..., "onset_time": ...}.

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data (rules A/B/C from the brief).

Method (stdlib only, deterministic, O(n log n)):
  1. Active readings: a reading counts as active when it is above both an
     absolute floor cutoff and a fraction of the local robust level
     (65th percentile of nearby readings). Inactive periods log low floor
     readings; isolated glitches survive this step but are removed by the
     median smoother below.
  2. Rules A/B on the active set: <15 active readings, or an active span
     under 14 days, is insufficient_data regardless of shape.
  3. A running median (window 5) tracks the active baseline. The pre
     level is the trimmed median of the first 15% of the span (extended
     to 25% when the early stretch is sparse); the noise scale is a
     one-sided (lower-half) robust sigma of the same window, so a
     restart transient cannot inflate it. A departure is a sustained
     excursion above pre level + max(2.5 sigma, 15% of pre).
  4. A departure that returns to baseline is a spike (unless it is a
     restart transient, a start transient, or recurring operating
     levels at a similar height); one that stays elevated is a step or
     a rise, told apart by transition duration and whether the level
     keeps rising after the transition. A confirmed change needs >=6
     readings spanning >=10 days before the onset and >=7 readings
     spanning >=14 days after it. An unconfirmed departure only at the
     very end (2-5 elevated readings, under 7 days) is
     insufficient_data (rule C); a transient, a lone glitch or a return
     to an earlier high regime is not.
  5. Onset is the midpoint between the last pre-departure active
     reading and the first departure active reading; for a rise it is
     refined by a Theil-Sen fit to the rising stretch, which recovers
     the start of a slow rise that crosses the departure threshold
     days late.
"""

import json
import math
import os
import sys
from bisect import bisect_left, insort

ABS_FLOOR = 0.15      # inactive floor readings sit below this in the dev data
REL_FLOOR = 0.25      # and below this fraction of the local robust level
LEVEL_WIN = 64        # half-window (index space) for the local level
LEVEL_Q = 0.65        # quantile of the local window used as the level
SMOOTH_WIN = 5        # running-median window on active readings
PRE_FRAC = 0.15       # first/last fraction of the span for pre/post levels
REL_SHIFT = 0.15      # relative level shift that counts as a departure
SIGMA_MULT = 2.5      # robust-sigma multiplier in the departure threshold
SIGMA_CAP = 0.12      # cap on sigma as a fraction of the pre level


def _quantile(sorted_vals, q):
    if not sorted_vals:
        return 0.0
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _median(vals):
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def _mad_sigma(vals, center):
    if not vals:
        return 0.0
    devs = sorted(abs(x - center) for x in vals)
    return 1.4826 * _median(devs)


def _local_levels(values, keep):
    """65th percentile of nearby values for each reading.

    Window: +-LEVEL_WIN readings by index.  `keep` is a boolean mask of
    which readings may contribute (all readings on pass 1, active ones
    on pass 2); a window with too few contributors falls back to the
    full-window level computed with every reading.
    """
    n = len(values)
    full = []          # sorted values in the full window
    sub = []           # sorted values of kept readings in the window
    out = [0.0] * n
    left = 0
    right = -1
    for i in range(n):
        lo = max(0, i - LEVEL_WIN)
        hi = min(n - 1, i + LEVEL_WIN)
        while right < hi:
            right += 1
            insort(full, values[right])
            if keep[right]:
                insort(sub, values[right])
        while left < lo:
            v = values[left]
            j = bisect_left(full, v)
            if j < len(full) and full[j] == v:
                del full[j]
            if keep[left]:
                j = bisect_left(sub, v)
                if j < len(sub) and sub[j] == v:
                    del sub[j]
            left += 1
        if len(sub) >= 5:
            out[i] = _quantile(sub, LEVEL_Q)
        else:
            out[i] = _quantile(full, LEVEL_Q)
    return out


def _active_mask(t, v):
    n = len(v)
    keep_all = [True] * n
    lvl1 = _local_levels(v, keep_all)
    act1 = [v[i] >= ABS_FLOOR and v[i] >= REL_FLOOR * lvl1[i]
            for i in range(n)]
    if sum(act1) < 5:
        return act1
    lvl2 = _local_levels(v, act1)
    act = [v[i] >= ABS_FLOOR and v[i] >= REL_FLOOR * lvl2[i]
           for i in range(n)]
    if sum(act) < 5:
        return act1
    return act


def _running_median(vals, w):
    n = len(vals)
    half = w // 2
    out = [0.0] * n
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out[i] = _median(vals[lo:hi])
    return out


def classify(t, v):
    n = len(t)
    if n == 0:
        return "insufficient_data", None
    act = _active_mask(t, v)
    ta = [t[i] for i in range(n) if act[i]]
    va = [v[i] for i in range(n) if act[i]]
    m = len(ta)

    # Rules A and B take precedence regardless of shape.
    if m < 15:
        return "insufficient_data", None
    span = ta[-1] - ta[0]
    if span < 14.0:
        return "insufficient_data", None

    s = _running_median(va, SMOOTH_WIN if m >= SMOOTH_WIN else m)
    t0, t1 = ta[0], ta[-1]
    # Pre window: first 15% of the span, extended (to at most 25%) until
    # it holds at least 8 active readings, so a sparse early stretch
    # does not leave the pre level to a handful of noisy readings.
    pre_end = t0 + PRE_FRAC * span
    pre_idx = [i for i in range(m) if ta[i] <= pre_end]
    while len(pre_idx) < 8 and pre_end < t0 + 0.25 * span:
        pre_end = t0 + 0.25 * span
        pre_idx = [i for i in range(m) if ta[i] <= pre_end]
    post_start = t1 - PRE_FRAC * span
    # Robust pre/post levels from RAW active values, trimmed of outliers
    # (a restart transient in the pre window must not inflate the level).
    def _trimmed(vals):
        if not vals:
            return 0.0, []
        med = _median(vals)
        keep = [x for x in vals if 0.75 * med <= x <= 1.25 * med] or vals
        return _median(keep), keep

    pre_raw = [va[i] for i in pre_idx]
    post_raw = [va[i] for i in range(m) if ta[i] >= post_start]
    if not pre_raw:
        pre_raw = va[: max(1, m // 10)]
    if not post_raw:
        post_raw = va[-max(1, m // 10):]
    pre_level, pre_keep = _trimmed(pre_raw)
    post_level, _ = _trimmed(post_raw)
    if pre_level <= 0:
        pre_level = _median(s) or 1.0
    # One-sided (lower-half) spread: an upward transient must not
    # inflate the noise scale the departure threshold uses.
    below = sorted(pre_level - x for x in pre_keep if x < pre_level)
    sig_pre = 1.4826 * _median(below) if below else 0.0
    sig_pre = min(sig_pre, SIGMA_CAP * pre_level)
    thresh = max(SIGMA_MULT * sig_pre, REL_SHIFT * pre_level)
    if thresh <= 0:
        thresh = 0.15 * pre_level or 1e-9

    # Sustained elevated runs of the smoothed series (flicker-merged).
    elev = [s[i] > pre_level + thresh for i in range(m)]
    raw = []
    i = 0
    while i < m:
        if elev[i]:
            j = i
            while j + 1 < m and elev[j + 1]:
                j += 1
            raw.append([i, j])
            i = j + 1
        else:
            i += 1
    runs = []
    for r in raw:
        if runs and r[0] - runs[-1][1] - 1 <= 3:
            runs[-1] = (runs[-1][0], r[1])
        else:
            runs.append((r[0], r[1]))
    sig_runs = []
    for (a, b) in runs:
        cnt = b - a + 1
        dur = ta[b] - ta[a]
        med = _median(s[a:b + 1])
        if cnt >= 3 and dur >= 1.0 and med > pre_level + thresh:
            sig_runs.append((a, b, med))

    def returns_to_baseline(a, b):
        """Sustained return to the pre level after index b."""
        need = 5
        cnt = 0
        first = None
        last = None
        for k in range(b + 1, m):
            if s[k] <= pre_level + thresh:
                if first is None:
                    first = ta[k]
                last = ta[k]
                cnt += 1
                if cnt >= need and last - first >= 3.0:
                    return True
            else:
                cnt = 0
                first = None
                last = None
        return False

    def is_transient(a, b, med):
        """Restart transient: starts just after a long inactive gap,
        decays from its start, and is brief."""
        if ta[b] - ta[a] >= 5.0:
            return False
        # gap before the run (no active readings for a while)?
        gap = 0.0
        if a > 0:
            gap = ta[a] - ta[a - 1]
        if gap < 7.0:
            return False
        first_half = _median(s[a:(a + b) // 2 + 1]) if b > a else s[a]
        second_half = _median(s[(a + b) // 2 + 1:b + 1]) if b > a else s[a]
        return first_half > second_half * 1.2

    def post_group(a, elevated_only):
        # Readings after index a confirming the change. For a persistent
        # level only ELEVATED readings count (the new level must persist);
        # for a spike ALL readings count (they confirm the recovery).
        if elevated_only:
            idx = [k for k in range(a, m) if s[k] > pre_level + thresh]
        else:
            idx = list(range(a, m))
        if not idx:
            return 0, 0.0
        return len(idx), ta[idx[-1]] - ta[idx[0]]

    def onset_of(a):
        if a <= 0:
            return ta[0]
        return 0.5 * (ta[a - 1] + ta[a])

    def step_or_rise(a, b):
        """Tell a persistent step from a sustained rise."""
        post = post_level
        total = post - pre_level
        if total <= 0:
            return "step_stable"
        # when the smoothed series first reaches halfway to the post
        # level: a step ramps in a day, a rise takes a long while, and
        # the post-step oscillation must not be read as a slow ramp.
        target = pre_level + 0.5 * total
        te = None
        for k in range(a, m):
            if s[k] >= target:
                te = k
                break
        trans_days = (ta[te] - ta[a]) if te is not None else (ta[-1] - ta[a])
        post_span = ta[-1] - ta[a]
        # end behaviour: compare the level just after the transition
        # with the level at the end. A step is flat there; a rise keeps
        # climbing. (A two-median or slope comparison over a short tail
        # is fooled by cycle phase when the total shift is small.)
        seg = m - (te if te is not None else a)
        k20 = max(1, int(0.2 * seg))
        first20 = _median(s[(te if te is not None else a):
                            (te if te is not None else a) + k20])
        last20 = _median(s[m - k20:])
        rising = last20 > first20 + 0.2 * total
        if trans_days > 0.25 * post_span or rising:
            return "sustained_rise"
        return "step_stable"

    def pre_ok(a):
        """Confirmed changes need >=6 readings spanning >=10 days
        before the onset (rules). An event at the very start has none."""
        return a >= 6 and ta[a - 1] - ta[0] >= 10.0

    def rise_onset(a):
        """Refine a rise onset: Theil-Sen slope over the raw active
        values from the event start until the level reaches 75% of the
        post level, then where that line meets the pre level. A slow
        rise crosses the departure threshold days after it really
        starts; the intersection recovers the start. The median
        residual intercept keeps glitches from bending the line.
        Clamped near the crossing-based onset."""
        post = post_level
        total = post - pre_level
        if total <= 0:
            return onset_of(a)
        target = pre_level + 0.75 * total
        te = None
        for k in range(a, m):
            if s[k] >= target:
                te = k
                break
        end = te if te is not None else m - 1
        xs = ta[a:end + 1]
        ys = va[a:end + 1]
        if len(xs) < 3:
            return onset_of(a)
        slopes = []
        for i in range(len(xs)):
            for j in range(i + 1, len(xs)):
                if xs[j] > xs[i]:
                    slopes.append((ys[j] - ys[i]) / (xs[j] - xs[i]))
        if not slopes:
            return onset_of(a)
        slope = _median(slopes)
        if slope <= 0:
            return onset_of(a)
        intercept = _median([ys[i] - slope * xs[i] for i in range(len(xs))])
        t_star = (pre_level - intercept) / slope
        cross = onset_of(a)
        lo = ta[a] - 15.0
        if lo <= t_star <= cross:
            return t_star
        return cross

    # Group significant runs into events separated by baseline returns.
    events = []  # (start, end, median level, returns?)
    for (a, b, med) in sig_runs:
        if events and not events[-1][3]:
            # previous event never returned: same event continues
            pa, _, _pm, _pr = events[-1]
            events[-1] = (pa, b, max(_pm, med), False)
        else:
            events.append((a, b, med, returns_to_baseline(a, b)))

    # 1. A persistent new level (never returns) is the change.
    for (a, b, med, ret) in events:
        if ret:
            continue
        if not pre_ok(a):
            return "insufficient_data", None
        cnt, pspan = post_group(a, True)
        if cnt >= 7 and pspan >= 14.0:
            lab = step_or_rise(a, b)
            if lab == "sustained_rise":
                return lab, rise_onset(a)
            return lab, onset_of(a)
        # unconfirmed departure at the end: rule C / transient / regime
        tail = [k for k in range(a, m) if va[k] > pre_level + thresh]
        if 2 <= len(tail) <= 5:
            t_last_pre = ta[a - 1] if a > 0 else ta[a]
            mid = 0.5 * (t_last_pre + ta[a])
            if ta[-1] - mid < 7.0:
                # restart transient right after a gap does not trigger C
                if a > 0 and ta[a] - ta[a - 1] >= 7.0:
                    return "no_change", None
                return "insufficient_data", None
        if cnt < 7 or pspan < 14.0:
            return "insufficient_data", None
        lab = step_or_rise(a, b)
        if lab == "sustained_rise":
            return lab, rise_onset(a)
        return lab, onset_of(a)

    # 2. No persistent level: spikes that return to baseline.
    spikes = []
    for (a, b, med, ret) in events:
        if not ret:
            continue
        if a == 0:
            continue  # starts at the series start: a restart transient
        if is_transient(a, b, med):
            continue
        spikes.append((a, b, med))
    if spikes:
        # recurring operating levels at a similar height are not a change
        peaks = sorted(med for (_, _, med) in spikes)
        if len(peaks) >= 2 and peaks[-1] <= 1.25 * peaks[0]:
            return "no_change", None
        a, b, _ = spikes[0]
        if not pre_ok(a):
            return "insufficient_data", None
        cnt, pspan = post_group(a, False)
        if cnt >= 7 and pspan >= 14.0:
            return "spike_recovery", onset_of(a)
        return "insufficient_data", None

    # 3. Only an unconfirmed tail departure (or nothing at all).
    if sig_runs:
        a, b, _ = sig_runs[-1]
        if a == 0:
            # departure at the series start that returned to baseline:
            # a restart transient, not a change
            return "no_change", None
        cnt, pspan = post_group(a, True)
        if cnt < 7 or pspan < 14.0:
            tail = [k for k in range(a, m) if va[k] > pre_level + thresh]
            if 2 <= len(tail) <= 5:
                t_last_pre = ta[a - 1] if a > 0 else ta[a]
                mid = 0.5 * (t_last_pre + ta[a])
                if ta[-1] - mid < 7.0:
                    if a > 0 and ta[a] - ta[a - 1] >= 7.0:
                        return "no_change", None
                    return "insufficient_data", None
            return "insufficient_data", None
    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if not names:
        sys.stderr.write("no .in files in %s\n" % in_dir)
        return 1
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        stem = name[:-3]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            data = json.load(fh)
        t = [float(x) for x in data["timestamps"]]
        v = [float(x) for x in data["values"]]
        label, onset = classify(t, v)
        out = {"label": label,
               "onset_time": (None if onset is None else round(float(onset), 4))}
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
