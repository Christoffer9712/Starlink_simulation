import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from compare_delay import read_measurements, starlink_slot, to_unix, SLOT_S, SLOT_OFFSET_S

def per_second_floor(log, q=0.10, skip_s=2.0, bin_s=1.0):
    """Measurements with slot number and time since slot start, and the q-quantile
    RTT per slot and bin_s-long bin. The first skip_s seconds of every slot are left out."""
    t = log["unix_s"].to_numpy()
    slot = starlink_slot(t)
    since_start = t - (slot * SLOT_S + SLOT_OFFSET_S)
    keep = since_start >= skip_s
    pings = log.assign(slot=slot, since_start=since_start,
                       bin=np.floor(since_start / bin_s) * bin_s + bin_s / 2)[keep]
    floor = pings.groupby(["slot", "bin"])["rtt"].quantile(q).reset_index()
    return pings, floor


def fit_line(x, y):
    """Slope, intercept, slope standard error and scatter around the line."""
    slope, intercept = np.polyfit(x, y, 1)
    residual = y - (intercept + slope * x)
    se = np.sqrt(residual.var(ddof=2) / ((x - x.mean()) ** 2).sum())
    return slope, intercept, se, residual.std(ddof=2)


def within_slot_slopes(csv_path, q=0.10, skip_s=2.0, bin_s=1.0):
    """Per 15 s slot: slope (ms/s) of the per-bin q-quantile RTT, its standard
    error and the scatter around the line."""
    _, floor = per_second_floor(read_measurements(csv_path), q, skip_s, bin_s)
    rows = []
    for s, g in floor.groupby("slot"):
        if len(g) < 5:                                    # too few bins with data
            continue
        slope, _, se, noise = fit_line(g["bin"].to_numpy(), g["rtt"].to_numpy())
        rows.append((s, slope, se, noise))
    out = pd.DataFrame(rows, columns=["slot", "slope_ms_per_s", "slope_se", "noise_ms"]).set_index("slot")

    print(f"{len(out)} slots | floor scatter per bin: median {out['noise_ms'].median():.2f} ms | "
          f"drift over a slot measurable to ±{2 * out['slope_se'].median() * SLOT_S:.2f} ms | "
          f"clear slope (> 2 SE) in {(out['slope_ms_per_s'].abs() > 2 * out['slope_se']).mean():.0%} of slots")
    return out


def plot_slot_examples(csv_path, slots=None, n=6, q=0.10, skip_s=2.0, bin_s=1.0,
                       result=None, out_png="slot_examples.png", seed=0):
    """Small plots of single 15 s slots, to get a feel for the noise.

    Each panel: every ping (grey), the q-quantile per bin (dots), the fitted
    line with its drift over the slot, and - if result from compare() is given -
    the predicted drift of the first-hop candidates, shifted to the measured
    level so only their slopes are compared.

    slots -- slot numbers to show; None picks half with the clearest slopes
             and half at random
    """
    log = read_measurements(csv_path)
    pings, floor = per_second_floor(log, q, skip_s, bin_s)
    fits = {s: fit_line(g["bin"].to_numpy(), g["rtt"].to_numpy())
            for s, g in floor.groupby("slot") if len(g) >= 5}

    if slots is None:
        clarity = pd.Series({s: abs(f[0]) / f[2] for s, f in fits.items()}).sort_values()
        clearest = list(clarity.index[-(n // 2):])
        rest = [s for s in fits if s not in clearest]
        random = list(np.random.default_rng(seed).choice(rest, n - len(clearest), replace=False))
        slots = sorted(clearest + random)

    cols = 3
    fig, axes = plt.subplots(int(np.ceil(len(slots) / cols)), cols,
                             figsize=(4.2 * cols, 3.2 * np.ceil(len(slots) / cols)),
                             squeeze=False, sharex=True)
    for ax, s in zip(axes.flat, slots):
        p, f = pings[pings["slot"] == s], floor[floor["slot"] == s]
        slope, intercept, se, noise = fits[s]
        x = np.array([skip_s, SLOT_S])

        ax.plot(p["since_start"], p["rtt"], ".", markersize=1.5, color="grey", alpha=0.4,
                label="pings")
        ax.plot(f["bin"], f["rtt"], "o", markersize=4, color="C4",
                label=f"{q:.0%} quantile per {bin_s:g} s")
        ax.plot(x, intercept + slope * x, "-", color="C1", linewidth=1.5,
                label="fitted drift")

        if result is not None:                            # candidates' predicted drift
            in_slot = result[starlink_slot(result["unix_s"]) == s]
            t_in = in_slot["unix_s"].to_numpy() - (s * SLOT_S + SLOT_OFFSET_S)
            curves = pd.DataFrame(list(in_slot["first_hop_rtt_ms"]), index=t_in)
            level = f["rtt"].mean()
            for n_c, sat in enumerate(curves.columns):
                c = curves[sat].dropna()
                ax.plot(c.index, c - c.mean() + level, "-", color="C2", linewidth=0.8,
                        alpha=0.5, label="candidates (shifted)" if n_c == 0 else None)

        start = pd.Timestamp(s * SLOT_S + SLOT_OFFSET_S, unit="s", tz="UTC").strftime("%H:%M:%S")
        ax.set_title(f"{start}  drift {slope * (SLOT_S - skip_s):+.1f} ± {2 * se * (SLOT_S - skip_s):.1f} ms\n"
                     f"scatter {noise:.2f} ms", fontsize=9)
        ax.set_ylim(f["rtt"].min() - 2, f["rtt"].max() + 6)   # zoom on the floor, not the spikes
        ax.grid(alpha=0.3)
    for ax in axes.flat[len(slots):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("seconds since slot start")
    for ax in axes[:, 0]:
        ax.set_ylabel("RTT (ms)")
    axes.flat[0].legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"wrote {out_png}")
    return slots

if __name__ == "__main__":
    csv = "data/ping_143.105.219.1.csv"
    within_slot_slopes(csv)
    times = ["2026-08-21T06:10:20Z", "2026-08-21T06:00:20Z", "2026-08-21T06:05:30Z"]
    plot_slot_examples(csv, slots=[int(starlink_slot(to_unix(t))) for t in times])