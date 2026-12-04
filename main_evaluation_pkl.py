"""
Evaluate a compare() pickle per 15 s Starlink slot.

1. Fixed delay per PoP: low quantiles of floor - reference in the slots closest to
   the PoP, against two references:
     * the direct path (up to satellite altitude, along it, down): model-free
     * the model's fastest path: the model's own fixed delay
2. Three predictions of the floor, compared slot by slot:
     * model    = model's fastest path + the model's fixed delay per PoP
     * geometry = direct path + the model-free fixed delay per PoP
     * baseline = 13 ms + 7 ms/1,000 km (literature)
   For each: violations (prediction above the floor), how long they last, the
   distribution of floor - prediction, and how well the prediction follows the floor.

Usage: python main_evaluation_pkl.py [comparison_all.pkl]
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluation.compare_delay import starlink_slot, interactive_plot_comparison, plot_comparison
from simulation_param import SPEED_OF_LIGHT_KM_S, EARTH_RADIUS_KM, BASELINE_INTERCEPT_MS, BASELINE_SLOPE_MS_PER_KM

PKL = "comparison_all_nominal_baseline.pkl"
FLOOR = "slot_floor_outside_in_ms"   # measured floor per slot
SAT_ALT_KM = 460.0                   # lowest broadband shell, for the direct path
CLOSEST = 0.25                       # fixed delay from the closest quarter of each PoP session
OFFSET_QUANTILE = "q10_ms"           # which low quantile is used as the fixed delay
TOL_MS = 1.0                         # violation: prediction > floor + TOL_MS
MIN_PINGS = 10                       # only slots with at least this many pings
COLORS = {"model": "#2ca02c", "geometry": "#7f7f7f", "baseline": "#8c564b"}
LABELS = {"model": "Model + fixed delay per PoP",
          "geometry": "Direct path + fixed delay per PoP",
          "baseline": f"Baseline {BASELINE_INTERCEPT_MS:g} ms + {BASELINE_SLOPE_MS_PER_KM * 1000:g} ms/1,000 km"}


# ---- slots ------------------------------------------------------------------------

def slot_table(pkl):
    """One row per 15 s slot with a reliable floor, leaving out ±2 slots around PoP changes."""
    r = pd.read_pickle(pkl)
    s = r.assign(slot=starlink_slot(r["unix_s"])).groupby("slot").first().reset_index()
    change = (s["pop"] != s["pop"].shift()).astype(float)
    near_change = change.rolling(5, center=True, min_periods=1).max() > 0
    keep = (s["slot_pings"] >= MIN_PINGS) & s[FLOOR].notna() & s["pop"].notna() & ~near_change
    return s[keep].reset_index(drop=True)


def is_close(s):
    """True for slots in the closest CLOSEST fraction of their PoP session (used for the fixed delay)."""
    limit = s.groupby("pop")["pop_distance_km"].transform(lambda d: d.quantile(CLOSEST))
    return s["pop_distance_km"] <= limit


# ---- fixed delay per PoP ---------------------------------------------------------------

#def direct_rtt_ms(d_km, h_km=SAT_ALT_KM):
#    """Shortest plausible round trip aircraft -> PoP: up to altitude h, along it, and down again."""
#    return 2 * (2 * h_km + d_km * (EARTH_RADIUS_KM + h_km) / EARTH_RADIUS_KM) / SPEED_OF_LIGHT_KM_S * 1000

MIN_ELEV_DEG = 20.0          # Baseline elevation angle


def direct_rtt_ms(d_km, h_km=SAT_ALT_KM, min_elev_deg=MIN_ELEV_DEG):
    """Shortest plausible round trip aircraft -> PoP through space: a slanted link up to a
    satellite at altitude h (seen at >= min_elev_deg), a straight laser link at that
    altitude if the two ends are too far apart for one satellite, and a slanted link down
    near the PoP. Using the farthest reachable satellite at each end is always shortest,
    since a diagonal is shorter than going up and then along."""
    theta = np.asarray(d_km, dtype=float) / EARTH_RADIUS_KM          # aircraft-PoP angle at Earth's centre
    e = np.radians(min_elev_deg)
    rs = EARTH_RADIUS_KM + h_km
    reach = np.arccos(EARTH_RADIUS_KM * np.cos(e) / rs) - e           # farthest satellite at that elevation
    a = np.minimum(reach, theta / 2)                                   # angle covered by each slanted link
    slant = np.sqrt(EARTH_RADIUS_KM**2 + rs**2 - 2 * EARTH_RADIUS_KM * rs * np.cos(a))
    laser = 2 * rs * np.sin((theta - 2 * a) / 2)                       # straight link between the two satellites
    return 2 * (2 * slant + laser) / SPEED_OF_LIGHT_KM_S * 1000

def fixed_delay_per_pop(s, reference_ms, n_boot=200, block=20):
    """Fixed delay per PoP: low quantiles of floor - reference_ms in the slots closest to the PoP.

    Each slot's floor - reference is an upper bound on the fixed delay (detours,
    satellite choice and queueing only add), so the low quantiles near the PoP, where
    the path is a simple bent pipe, come closest to it.

    reference_ms -- per slot: direct_rtt_ms(distance) for the model-free value,
                    or the model's estimate for the model's own fixed delay
    n_boot, block -- block bootstrap (blocks of 20 slots = 5 min) for a 90 % interval of q10
    edge_slope   -- slope of the floor's lower edge (10 % quantile per distance bin) over
                    the whole session; about 7.15 ms per 1,000 km = the best paths stay direct
    """
    s = s.assign(gap=s[FLOOR] - reference_ms, close=is_close(s)).dropna(subset=["gap"])
    rng = np.random.default_rng(0)
    rows = {}
    for pop, g in s.groupby("pop"):
        close = g[g["close"]]
        row = dict(slots=len(close), from_km=close["pop_distance_km"].min(), to_km=close["pop_distance_km"].max())
        for p in (2, 5, 10, 20):
            row[f"q{p:02d}_ms"] = close["gap"].quantile(p / 100)

        blocks = [b["gap"] for _, b in close.groupby(np.arange(len(close)) // block)]
        boot = [pd.concat([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))]).quantile(0.1)
                for _ in range(n_boot)]
        row["q10_ci_low_ms"], row["q10_ci_high_ms"] = np.percentile(boot, [5, 95])

        edge = (g.groupby(pd.cut(g["pop_distance_km"], 8), observed=True)
                 .agg(d=("pop_distance_km", "median"), floor=(FLOOR, lambda x: x.quantile(0.1))))
        row["edge_slope_ms_per_1000km"] = (1000 * np.polyfit(edge["d"], edge["floor"], 1)[0]
                                           if len(edge) >= 3 else np.nan)
        rows[pop] = row
    return pd.DataFrame(rows).T


# ---- predictions and their evaluation ---------------------------------------------------

def predictions(s, offsets):
    """Predicted floor per slot. offsets: {"model": {pop: ms}, "geometry": {pop: ms}}."""
    return {"model": s["estimated_rtt_ms"] + s["pop"].map(offsets["model"]),
            "geometry": direct_rtt_ms(s["pop_distance_km"]) + s["pop"].map(offsets["geometry"]),
            "baseline": s["baseline_rtt_ms"]}


def violations(floor, pred, slot):
    """For slots with a prediction: True where it is above the floor + TOL_MS. Also their slots."""
    has = pred.notna()
    return (floor[has] - pred[has]) < -TOL_MS, slot[has]


def run_lengths(violation, slot):
    """Length of every run of violations in consecutive slots; a skipped slot ends a run."""
    start = violation & (~violation.shift(fill_value=False) | (slot.diff() != 1))
    return start.cumsum()[violation].value_counts().to_numpy()


def stats(floor, pred, slot):
    """Violations, gap and agreement between the measured floor and a prediction."""
    has = pred.notna()
    f, p, sl = floor[has], pred[has], slot[has]
    gap = f - p                                          # negative: prediction above the floor
    violation, _ = violations(floor, pred, slot)
    runs = run_lengths(violation, sl)
    consecutive = sl.diff() == 1                         # changes only between neighbouring slots
    return dict(
        slots=len(f),
        no_prediction=int((~has).sum()),
        violations_pct=100 * violation.mean(),
        violation_runs=len(runs),
        single_slot_runs_pct=100 * np.mean(runs == 1) if len(runs) else np.nan,
        longest_run_slots=int(runs.max()) if len(runs) else 0,
        gap_q02_ms=gap.quantile(0.02),
        gap_median_ms=gap.median(),
        cov_ms2=f.cov(p),
        corr=f.corr(p),
        corr_changes=f.diff()[consecutive].corr(p.diff()[consecutive]),
    )


def run_table(floor, pred, slot, longest=5):
    """Violation runs by length (longest = 'longest or more'): number, % of runs, % of violating slots."""
    violation, sl = violations(floor, pred, slot)
    runs = run_lengths(violation, sl)
    t = (pd.DataFrame({"length": np.minimum(runs, longest), "slots": runs})
         .groupby("length").agg(runs=("slots", "size"), slots=("slots", "sum"))
         .reindex(range(1, longest + 1), fill_value=0))
    t["% of runs"] = 100 * t["runs"] / max(t["runs"].sum(), 1)
    t["% of violating slots"] = 100 * t["slots"] / max(t["slots"].sum(), 1)
    return t.rename(index={longest: f"{longest}+"})


def print_stats(title, s, preds):
    print(f"\n{title}\n", pd.DataFrame({n: stats(s[FLOOR], p, s["slot"]) for n, p in preds.items()}).round(2))


# ---- plots -----------------------------------------------------------------------------

def plot(s, preds, out_png="evaluation.png"):
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))

    # 1. Distribution of floor - prediction (left of the dashed line = violation)
    bins = np.arange(-10, 40.5, 0.5)
    for name, p in preds.items():
        ax[0, 0].hist((s[FLOOR] - p).dropna(), bins=bins, histtype="step", lw=1.5,
                      color=COLORS[name], label=LABELS[name])
    ax[0, 0].axvline(-TOL_MS, color="black", lw=1, ls="--", label=f"violation threshold (-{TOL_MS:g} ms)")
    ax[0, 0].set(xlabel="Measured floor - prediction (ms)", ylabel="Slots",
                 title="Gap between measured floor and prediction")
    ax[0, 0].legend(frameon=False)

    # 2. Violations against tightness, shifting each prediction by -10 ... +15 ms.
    #    A lower bound of 0 never violates but has a huge gap; lower-left is better.
    #    Dots: the predictions as they are (no shift).
    for name, p in preds.items():
        gaps = [s[FLOOR] - (p + shift) for shift in np.arange(-10, 15.5, 0.5)]
        ax[0, 1].plot([g.median() for g in gaps], [100 * (g.dropna() < -TOL_MS).mean() for g in gaps],
                      color=COLORS[name], lw=1.5, label=LABELS[name])
        g = (s[FLOOR] - p).dropna()
        ax[0, 1].plot(g.median(), 100 * (g < -TOL_MS).mean(), "o", color=COLORS[name], ms=8)
    ax[0, 1].set(xlabel="Median gap between floor and prediction (ms)", ylabel="Slots violated (%)",
                 xlim=(-2, 15), ylim=(0, 50), title="Violations against tightness")
    ax[0, 1].legend(frameon=False)

    # 3. How long violations last
    width = 0.8 / len(preds)
    for n, (name, p) in enumerate(preds.items()):
        t = run_table(s[FLOOR], p, s["slot"])
        ax[1, 0].bar(np.arange(len(t)) + (n - (len(preds) - 1) / 2) * width, t["% of violating slots"],
                     width, color=COLORS[name], label=LABELS[name])
    ax[1, 0].set_xticks(np.arange(len(t)), t.index)
    ax[1, 0].set(xlabel="Length of the violation run (consecutive slots)", ylabel="% of violating slots",
                 title="How long violations last")
    ax[1, 0].legend(frameon=False)

    # 4. Floor against prediction (below the dashed line = prediction above the floor)
    for name, p in preds.items():
        ax[1, 1].scatter(p, s[FLOOR], s=4, alpha=0.3, color=COLORS[name], label=LABELS[name])
    lims = [10, 60]
    ax[1, 1].plot(lims, lims, color="black", lw=1, ls="--", label="prediction = floor")
    ax[1, 1].set(xlabel="Prediction (ms)", ylabel="Measured floor (ms)", xlim=lims, ylim=lims,
                 title="Measured floor against prediction")
    ax[1, 1].legend(frameon=False, markerscale=3)

    for a in ax.flat:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"wrote {out_png}")


def plot_overhead(s, out_png="overhead_per_pop.png"):
    """Floor minus the direct path against distance to the PoP, one panel per PoP.
    A flat lower edge means the best paths stay direct as the aircraft moves away."""
    s = s.assign(overhead=s[FLOOR] - direct_rtt_ms(s["pop_distance_km"]))
    pops = list(dict.fromkeys(s["pop"]))                       # in flight order
    fig, axes = plt.subplots(1, len(pops), figsize=(2.6 * len(pops), 3.5), sharey=True, squeeze=False)
    for a, pop in zip(axes[0], pops):
        g = s[s["pop"] == pop]
        a.scatter(g["pop_distance_km"], g["overhead"], s=3, alpha=0.3, color="#555555")
        a.set(title=pop, xlabel="Distance to PoP (km)")
        a.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set(ylabel="Floor - direct path (ms)", ylim=(0, 40))
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"wrote {out_png}")


# ---- main ------------------------------------------------------------------------------

def main():
    pkl = sys.argv[1] if len(sys.argv) > 1 else PKL
    #interactive_plot_comparison(pd.read_pickle(pkl), "delay_comparison_all.html", k=1)
    plot_comparison("comparison_all_nominal_baseline.pkl", "comparison_all.png", offset_ms=7, dpi=600)

    s = slot_table(pkl)
    print(f"{len(s)} reliable slots, tolerance {TOL_MS:g} ms")

    # 1. Fixed delay per PoP, from the slots closest to the PoP
    geometry = fixed_delay_per_pop(s, direct_rtt_ms(s["pop_distance_km"]))
    model = fixed_delay_per_pop(s, s["estimated_rtt_ms"])
    print("\nFixed delay per PoP, model-free (floor - direct path):\n", geometry.round(1))
    print("\nFixed delay per PoP, model (floor - model's fastest path):\n", model.round(1))
    print("\nModel's detour over the direct path near the PoP (difference of the q10s):\n",
          (geometry["q10_ms"] - model["q10_ms"]).round(1))
    plot_overhead(s)

    # 2. Predictions with these fixed delays
    offsets = {"model": model[OFFSET_QUANTILE], "geometry": geometry[OFFSET_QUANTILE]}
    preds = predictions(s, offsets)
    print_stats("All slots:", s, preds)
    far = ~is_close(s)                                     # slots not used for the fixed delays
    print_stats("Slots not used for the fixed delay (fair test):", s[far], predictions(s[far], offsets))
    for n, p in preds.items():
        print(f"\nViolation runs, {LABELS[n]}:\n{run_table(s[FLOOR], p, s['slot']).round(1)}")

    per_pop = {(pop, n): stats(g[FLOOR], p, g["slot"])
               for pop, g in s.groupby("pop") for n, p in predictions(g, offsets).items()}
    cols = ["slots", "violations_pct", "gap_q02_ms", "gap_median_ms", "corr", "corr_changes"]
    print("\nPer PoP:\n", pd.DataFrame(per_pop).T[cols].round(2))
    plot(s, preds)


if __name__ == "__main__":
    main()