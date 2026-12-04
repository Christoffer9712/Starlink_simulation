"""
compare_delay.py

Compare measured RTTs with a propagation-only RTT floor from the network graph.

For every time step in the interval:
  * measured: mean of the RTT measurements falling into that time step, for
    the outside-in and (if given) the inside-out measurements separately
  * slot floor: a low quantile (FLOOR_QUANTILE, 5 %) of the measured RTTs in
    the 15 s Starlink scheduling slot the step falls into (slots start at
    :12, :27, :42 and :57 past each minute), over both directions together.
    This is what the shortest-path estimate should match: the fastest the
    network delivered while the satellite assignment was fixed. The floors
    of the two directions are also kept separately, to check that they agree.
  * PoP: the PoP code of the outside-in measurement (source_pop). Steps
    without one use the last measured PoP (the next one at the start).
  * estimated: 2 x the one-way propagation delay of the fastest path from the
    aircraft to that PoP. Space links (ISL, feeder, aircraft) carry light at c,
    ground links carry it in fibre at c / 1.468. Processing and queueing are
    not included, so this is a lower bound on the RTT.
  * first-hop satellites: the fastest path via every satellite linked to the
    aircraft (first_hop_rtt_ms, by satellite name). The plot shows the
    satellites that are among the k fastest at some point, one curve each.
  * distance baseline (if sc is given): the empirical minimum-RTT model from
    the literature, 13 ms + 7 ms per 1,000 km of aircraft-PoP great-circle
    distance (about 13 ms at the PoP, about 35 ms at 3,000 km).
  * best match: per 15 s slot, the first-hop satellite whose estimate plus a
    constant processing offset is closest to the slot floor (see
    match_first_hops). If the matches are close, the measured RTT is explained
    by Starlink's choice of satellite.

The paths (node IDs from the aircraft to the PoP) are kept in the result, so
the viewer can draw them (save_html(..., comparison=result)).

Usage:
    result = compare(sc.unix_s, (start, end), tg, "outside_in_ping.csv",
                     "inside_out_ping.csv")
"""
import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import json
from plotly.subplots import make_subplots
from simulation_param import (EARTH_RADIUS_KM, NETWORK_UPDATE_INTERVAL, BASELINE_INTERCEPT_MS, BASELINE_SLOPE_MS_PER_KM,
                              SPACE_LINK_TYPES, AIRCRAFT, POP_ALIASES, SLOT_OFFSET_S, FLOOR_QUANTILE, SLIDER_STEP_MS,
                              FIBRE_REFRACTIVE_INDEX, SPEED_OF_LIGHT_KM_S)

import matplotlib.pyplot as plt
import matplotlib.dates as mdates


def compare(unix_s, time_interval, tg, delay_meas_csv, delay_meas_inside_out_csv=None,
            out_html=None, every=1, k=1, sc=None, offset_ms = 0):
    """Plot measured RTT vs the estimated RTT floor and return a table per time step.

    unix_s         -- simulation times, e.g. sc.unix_s
    time_interval  -- (start, end) as Unix seconds or ISO strings, inside unix_s
    tg             -- TemporalGraph from build_temporal_graph
    delay_meas_csv -- outside-in measurement log with columns timestamp, rtt, source_pop
    delay_meas_inside_out_csv
                   -- inside-out measurement log with columns timestamp (Unix
                      seconds or date strings) and rtt; None if there is none
    out_html       -- where to save the interactive plot
    every          -- evaluate only every n-th time step (faster for long intervals)
    k              -- plot the satellites that are among the k fastest first hops
                      at some point (k = 1 plots only the fastest path)
    sc             -- the Scenario (aircraft positions and PoP table); if given,
                      the distance baseline is added. None leaves it out.
    """
    unix_s = np.asarray(unix_s, dtype=float)
    steps = steps_in_interval(unix_s, time_interval)[::every]

    outside_in = read_measurements(delay_meas_csv)
    inside_out = (read_measurements(delay_meas_inside_out_csv)
                  if delay_meas_inside_out_csv else outside_in.iloc[:0])

    # Mean RTT per time step, per direction
    outside = measured_per_step(outside_in, unix_s).reindex(steps)
    inside = measured_per_step(inside_out, unix_s).reindex(steps)
    pop_per_step = outside["pop"].ffill().bfill().replace(POP_ALIASES)

    # RTT floor per 15 s slot: per direction, and over both together
    floor_outside_in = floor_per_slot(outside_in)
    floor_inside_out = floor_per_slot(inside_out)
    floor_both = floor_per_slot(pd.concat([outside_in, inside_out]))

    # Paths once per 15 s slot: in its middle, using only links that last the whole slot
    per_slot = {}
    for slot, (first, middle, last) in slot_steps(unix_s, steps).items():
        pop = pop_per_step[middle]
        G = stable_graph(tg, first, middle, last, pop)
        options = fastest_paths_per_first_hop(G, pop, offset_ms=offset_ms)
        path = options[0][1] if options else []
        per_slot[slot] = (pop, options, link_types(G, path))

    rows = []
    for i in steps:
        slot = starlink_slot(unix_s[i])
        pop, options, types = per_slot[slot]
        fastest = options[:k]
        estimated_rtt_ms, path = options[0] if options else (np.nan, [])
        rows.append(dict(
            unix_s=unix_s[i],
            measured_rtt_ms=outside.loc[i, "rtt_ms"],
            n_measurements=int(np.nan_to_num(outside.loc[i, "n"])),
            inside_out_rtt_ms=inside.loc[i, "rtt_ms"],
            n_inside_out=int(np.nan_to_num(inside.loc[i, "n"])),
            slot_floor_ms=floor_both["floor"].get(slot, np.nan),
            slot_floor_outside_in_ms=floor_outside_in["floor"].get(slot, np.nan),
            slot_floor_inside_out_ms=floor_inside_out["floor"].get(slot, np.nan),
            slot_pings=int(floor_both["size"].get(slot, 0)),
            pop=pop,
            pop_measured_in_step=pd.notna(outside.loc[i, "pop"]),
            estimated_rtt_ms=estimated_rtt_ms,
            path=path,
            k_rtt_ms=[rtt for rtt, _ in fastest],             # one per first-hop satellite
            k_paths=[p for _, p in fastest],
            first_hop_rtt_ms={p[1]: rtt for rtt, p in options},  # every first-hop satellite
            path_types=types,
            isl_hops=types.count("isl"),
            pop_distance_km=pop_distance_km(sc, i, pop),
            aircraft_lat_deg=np.nan if sc is None else float(sc.aircraft_lla[i][0]),
            n_first_hops=len(options),
        ))
    result = pd.DataFrame(rows)
    result["baseline_rtt_ms"] = (BASELINE_INTERCEPT_MS
                                 + BASELINE_SLOPE_MS_PER_KM * result["pop_distance_km"])

    # Best-matching first-hop satellite per slot, copied to every step of the slot
    #slots = match_first_hops(result)
    #predicted = dict(zip(slots.index, slots["predicted_ms"]))
    #slot_of_step = starlink_slot(result["unix_s"])
    #result["match_ms"] = [predicted.get(s, np.nan) for s in slot_of_step]
    #result["match_sat"] = [] #[slots["best_sat"].get(s) for s in slot_of_step]

    if out_html is not None:
        interactive_plot_comparison(result, out_html, k)
    print_summary(result)
    return result


# ---- estimated RTT floor -----------------------------------------------------

def one_way_delay_ms(u, v, link):
    """Propagation delay of one link, from its length and medium."""
    speed = SPEED_OF_LIGHT_KM_S
    if link["type"] not in SPACE_LINK_TYPES:
        speed /= FIBRE_REFRACTIVE_INDEX
    return link["distance_km"] / speed * 1000.0


def link_types(G, path):
    return [G.edges[a, b]["type"] for a, b in zip(path, path[1:])]


def fastest_paths_per_first_hop(G, pop_code, offset_ms=0, k=None):
    """[(RTT floor in ms, path aircraft -> pop:<code>), ...]: for every satellite
    linked to the aircraft, the fastest path through it; fastest first, the k
    fastest only if k is given. [] if the PoP is unknown or unreachable."""
    target = f"pop:{pop_code}"
    if pd.isna(pop_code) or target not in G or AIRCRAFT not in G:
        return []

    # Fastest path from the PoP to every satellite, never via the aircraft
    without_aircraft = nx.restricted_view(G, [AIRCRAFT], [])
    delay_ms, path_from_pop = nx.single_source_dijkstra(without_aircraft, target,
                                                        weight=one_way_delay_ms)
    options = []
    for sat in G.neighbors(AIRCRAFT):
        if sat in delay_ms:
            one_way = one_way_delay_ms(AIRCRAFT, sat, G.edges[AIRCRAFT, sat]) + delay_ms[sat]
            options.append((2.0 * one_way + offset_ms, [AIRCRAFT] + path_from_pop[sat][::-1]))
    return sorted(options, key=lambda option: option[0])[:k]


# ---- which first-hop satellite explains the measured floor -------------------------

'''
def match_first_hops(result, min_pings=20):
    """Per 15 s slot: the first-hop satellite whose estimated RTT plus a constant
    processing offset is closest to the measured slot floor.

    min_pings -- only slots with at least this many measurements

    Returns one row per slot (index: slot number) with the floor, the best
    satellite, its estimate, predicted_ms = estimate + offset, mismatch_ms =
    floor - predicted, its rank among the candidates (1 = fastest), the number
    of candidates and whether the best satellite differs from the previous slot.
    """
    r = result[result["slot_pings"] >= min_pings]
    slot = starlink_slot(r["unix_s"])

    # Median estimate per slot and first-hop satellite (one column per satellite)
    candidates = (pd.DataFrame(list(r["first_hop_rtt_ms"]), index=r.index)
                  .groupby(slot).median().dropna(how="all"))
    floor = r["slot_floor_ms"].groupby(slot).first().reindex(candidates.index)
    if candidates.empty:
        return pd.DataFrame(columns=["floor_ms", "best_sat", "best_rtt_ms", "predicted_ms",
                                     "mismatch_ms", "rank", "n_candidates", "changed"])

    best = (candidates).sub(floor, axis=0).abs().idxmin(axis=1)
    best_rtt = pd.Series([candidates.at[s, sat] for s, sat in best.items()], index=best.index)
    slots = pd.DataFrame({
        "NETWORK_UPDATE_INTERVALtart_unix": best.index * NETWORK_UPDATE_INTERVAL + SLOT_OFFSET_S,
        "floor_ms": floor,
        "best_sat": best.str.removeprefix("sat:"),
        "best_rtt_ms": best_rtt,
        "predicted_ms": best_rtt,
        "mismatch_ms": floor - (best_rtt),
        "rank": candidates.lt(best_rtt, axis=0).sum(axis=1) + 1,
        "n_candidates": candidates.notna().sum(axis=1),
    })
    slots["changed"] = slots["best_sat"] != slots["best_sat"].shift()

    # Null check: how well would the floors match if they were shuffled between slots?
    # With many candidates, something is always close; real matches must be clearly better.
    shuffled = floor.sample(frac=1, random_state=0).to_numpy()
    slots.attrs["shuffled_median_mismatch_ms"] = float(
        (candidates).sub(shuffled, axis=0).abs().min(axis=1).median())
    return slots
'''

def pop_distance_km(sc, i, pop_code):
    """Great-circle distance from the aircraft at time step i to the PoP; nan if
    sc is None or the PoP is not in sc.pops."""
    if sc is None:
        return np.nan
    pop = sc.pops[sc.pops["code"] == pop_code]
    if pop.empty:
        return np.nan
    lat1, lon1 = np.radians(sc.aircraft_lla[i][:2])
    lat2, lon2 = np.radians([pop["lat"].iloc[0], pop["lon"].iloc[0]])
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return float(2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a)))


# ---- measurements --------------------------------------------------------------

def read_measurements(csv_path):
    """The measurement log with an added unix_s column."""
    log = pd.read_csv(csv_path)
    return log.assign(unix_s=to_unix(log["timestamp"]))


def measured_per_step(log, unix_s):
    """Mean RTT ("rtt_ms") and number of measurements ("n") per simulation time
    step, plus the PoP code ("pop") if the log has a source_pop column.

    A measurement at time t belongs to step i when unix_s[i] <= t < unix_s[i + 1].
    The last step lasts as long as a typical step. Steps without measurements
    are left out.
    """
    t = log["unix_s"].to_numpy()

    # Step each measurement falls into: the last step that starts at or before t
    step = np.searchsorted(unix_s, t, side="right") - 1

    # Keep only measurements between the start of the first step and the end of the last
    step_length = np.median(np.diff(unix_s)) if len(unix_s) > 1 else 1.0
    end_of_simulation = unix_s[-1] + step_length
    in_simulation = (step >= 0) & (t < end_of_simulation)

    per_step = log[in_simulation].assign(step=step[in_simulation]).groupby("step")
    columns = dict(rtt_ms=("rtt", "mean"), n=("rtt", "size"))
    if "source_pop" in log:
        columns["pop"] = ("source_pop", "first")
    return per_step.agg(**columns)


def floor_per_slot(log):
    """RTT floor (the FLOOR_QUANTILE quantile) and number of measurements per 15 s slot."""
    rtt = log.groupby(starlink_slot(log["unix_s"]))["rtt"]
    return pd.DataFrame({"floor": rtt.quantile(FLOOR_QUANTILE), "size": rtt.size()})


def starlink_slot(unix_s):
    """Number of the 15 s Starlink slot each Unix time falls into."""
    return np.floor((np.asarray(unix_s) - SLOT_OFFSET_S) / NETWORK_UPDATE_INTERVAL).astype(int)


def to_unix(value):
    """Unix seconds from numbers (already Unix seconds) or date strings (UTC if no
    zone is given). Works on a single value or a column."""
    if isinstance(value, (int, float, np.number)):
        return float(value)
    if isinstance(value, pd.Series) and pd.api.types.is_numeric_dtype(value):
        return value.astype(float)
    ts = pd.to_datetime(value, utc=True)
    return (ts - pd.Timestamp(0, tz="UTC")) / pd.Timedelta(seconds=1)


def steps_in_interval(unix_s, time_interval):
    start, end = (to_unix(x) for x in time_interval)
    if not unix_s[0] <= start <= end <= unix_s[-1]:
        raise ValueError(f"interval {start:.0f}–{end:.0f} is not inside the simulation "
                         f"{unix_s[0]:.0f}–{unix_s[-1]:.0f}")
    return np.where((unix_s >= start) & (unix_s <= end))[0]


# ---- output --------------------------------------------------------------------

COLORS = {"outside_in": "#1f77b4", "inside_out": "#9467bd", "floor": "#ff7f0e",
          "estimate": "#2ca02c", "match": "#d62728", "baseline": "#8c564b"}


def interactive_plot_comparison(result, out_html, k=1):
    """Interactive plot (Plotly, HTML): hover shows the values, clicking a legend
    entry hides or shows it, dragging zooms in, double-click zooms out."""
    time = pd.to_datetime(result["unix_s"], unit="s", utc=True)
    with_latitude = result["aircraft_lat_deg"].notna().any()
    fig = make_subplots(rows=2 if with_latitude else 1, cols=1, shared_xaxes=True,
                        row_heights=[0.75, 0.25] if with_latitude else [1.0],
                        vertical_spacing=0.04)

    def points(y, name, color, n):
        fig.add_trace(go.Scatter(
            x=time, y=y, name=name, mode="markers", customdata=n,
            marker=dict(size=4, color=color, opacity=0.7),
            hovertemplate=name + ": %{y:.1f} ms (%{customdata} measurements)<extra></extra>"),
            row=1, col=1)

    def line(y, name, color, hover, customdata=None, width=2, dash=None, steps=False):
        fig.add_trace(go.Scatter(
            x=time, y=y, name=name, mode="lines", customdata=customdata,
            line=dict(color=color, width=width, dash=dash, shape="hv" if steps else "linear"),
            hovertemplate=hover + "<extra></extra>"), row=1, col=1)

    points(result["inside_out_rtt_ms"], "Measured RTT, inside-out (mean per time step)",
           COLORS["inside_out"], result["n_inside_out"])
    points(result["measured_rtt_ms"], "Measured RTT, outside-in (mean per time step)",
           COLORS["outside_in"], result["n_measurements"])

    # One curve per first-hop satellite that is among the k fastest at some point
    shifted = []                                       # (trace index, values) moved by the slider
    if k > 1:
        curves = pd.DataFrame(list(result["first_hop_rtt_ms"]), index=result.index)
        shown = sorted({path[1] for paths in result["k_paths"] for path in paths}
                       & set(curves.columns))
        for n, sat in enumerate(shown):
            fig.add_trace(go.Scatter(
                x=time, y=curves[sat], name=f"Estimated RTT via other first-hop satellites (top {k})",
                legendgroup="candidates", showlegend=n == 0, mode="lines",
                line=dict(color=COLORS["estimate"], width=1), opacity=0.35,
                hovertemplate=f"via {sat.removeprefix('sat:')}: %{{y:.1f}} ms<extra></extra>"),
                row=1, col=1)
            shifted.append((len(fig.data) - 1, curves[sat].to_numpy()))

    line(result["slot_floor_ms"],
         f"{FLOOR_QUANTILE:.0%} quantile of measured RTT per 15 s Starlink slot (both directions)",
         COLORS["floor"], "slot floor: %{y:.1f} ms (%{customdata} pings in slot)",
         customdata=result["slot_pings"], steps=True)
    first_hop = [path[1].removeprefix("sat:") if len(path) > 1 else "" for path in result["path"]]
    line(result["estimated_rtt_ms"], "Estimated RTT floor to the measured PoP (fastest path)",
         COLORS["estimate"], "fastest path: %{y:.1f} ms via %{customdata[0]}, "
                             "%{customdata[1]} laser hops",
         customdata=np.column_stack([first_hop, result["isl_hops"]]), width=2.5, steps=True)
    shifted.append((len(fig.data) - 1, result["estimated_rtt_ms"].to_numpy()))
    if result["baseline_rtt_ms"].notna().any():
        line(result["baseline_rtt_ms"],
             "Distance baseline: 13 ms + 7 ms per 1,000 km to the PoP (literature)",
             COLORS["baseline"], "distance baseline: %{y:.1f} ms (%{customdata:,.0f} km to the PoP)",
             customdata=result["pop_distance_km"], dash="dashdot")
    #line(result["match_ms"], "Best-matching first-hop satellite + offset, per slot",
    #     COLORS["match"], "best match: %{y:.1f} ms via %{customdata}",
    #     customdata=result["match_sat"], width=1.5, dash="dash", steps=True)

    # Lower panel: aircraft latitude, with the number of first-hop satellites on hover
    if with_latitude:
        fig.add_trace(go.Scatter(
            x=time, y=result["aircraft_lat_deg"], name="Aircraft latitude", mode="lines",
            customdata=result["n_first_hops"], line=dict(color="#555555", width=2, shape="hv"),
            hovertemplate="latitude %{y:.2f}°, %{customdata} first-hop satellites<extra></extra>"),
            row=2, col=1)
        fig.add_hline(y=55, row=2, col=1, line=dict(color="#999999", width=1, dash="dash"))
        fig.update_yaxes(title_text="Latitude (°)", showgrid=True, gridcolor="#eeeeee", row=2, col=1)

    # Starlink slot boundaries, and a dotted line with the code wherever the PoP changes
    shapes = [dict(type="line", xref="x", yref="paper", y0=0, y1=1, line=dict(color="#dddddd", width=1),
                   x0=pd.to_datetime(b * NETWORK_UPDATE_INTERVAL + SLOT_OFFSET_S, unit="s", utc=True),
                   x1=pd.to_datetime(b * NETWORK_UPDATE_INTERVAL + SLOT_OFFSET_S, unit="s", utc=True))
              for b in np.unique(starlink_slot(result["unix_s"]))[1:]
              if result["unix_s"].iloc[-1] - result["unix_s"].iloc[0] <= 2 * 3600]
    changes = (result["pop"] != result["pop"].shift()) & result["pop"].notna()   # no markers where the PoP is unknown
    annotations = []
    for n, (t, pop) in enumerate(zip(time[changes], result["pop"][changes])):
        shapes.append(dict(type="line", xref="x", yref="paper", x0=t, x1=t, y0=0, y1=1,
                           line=dict(color="black", width=1, dash="dot")))
        annotations.append(dict(x=t, y=1.0 - 0.05 * (n % 2), xref="x", yref="paper", text=pop,
                                showarrow=False, xanchor="left", yanchor="top", font=dict(size=11)))

    # Slider: add a fixed delay to all estimates. The browser adds it when the slider moves,
    # so each curve is stored once instead of once per slider position.
    traces = [t for t, _ in shifted]
    base = [np.round(y, 2).tolist() for _, y in shifted]
    slider = dict(active=0, x=0, len=1.0, y=1.02, yanchor="bottom", pad=dict(t=0, b=10),
                  currentvalue=dict(prefix="Fixed delay added to the estimates: ", suffix=" ms"),
                  steps=[dict(label=f"{shift:g}", method="skip")
                         for shift in np.arange(0, 30 + SLIDER_STEP_MS / 2, SLIDER_STEP_MS)])
    shift_script = """
    var gd = document.getElementById('{plot_id}');
    var traces = %s, base = %s;
    gd.on('plotly_sliderchange', function (e) {
        var shift = parseFloat(e.step.label);
        var y = base.map(function (b) { return b.map(function (v) { return v + shift; }); });
        Plotly.restyle(gd, {y: y}, traces);
    });
    """ % (json.dumps(traces), json.dumps(base))
    fig.update_layout(
        template="simple_white", height=750 if with_latitude else 600,
        legend=dict(orientation="h", yanchor="top", y=-0.12, xanchor="center", x=0.5),
        margin=dict(t=110), sliders=[slider])
    for shape in shapes:
        fig.add_shape(shape)
    for annotation in annotations:
        fig.add_annotation(annotation)
    fig.update_yaxes(title_text="RTT (ms)", showgrid=True, gridcolor="#eeeeee", row=1, col=1)
    fig.update_xaxes(title_text="Time (UTC)", showgrid=False, row=2 if with_latitude else 1, col=1)
    fig.write_html(out_html, include_plotlyjs="cdn", post_script=shift_script)
    print(f"wrote {out_html}")


def print_summary(result):
    def describe(name, gap):
        gap = gap.dropna()
        if gap.empty:
            return f"{name}: no time steps to compare"
        return (f"{name}: {len(gap)} steps, median {gap.median():.1f} ms, "
                f"min {gap.min():.1f} ms, max {gap.max():.1f} ms")

    print(describe("outside-in - estimated", result["measured_rtt_ms"] - result["estimated_rtt_ms"]))
    print(describe("inside-out - estimated", result["inside_out_rtt_ms"] - result["estimated_rtt_ms"]))
    print(describe("slot floor - estimated", result["slot_floor_ms"] - result["estimated_rtt_ms"]))
    print(describe("slot floor - distance baseline",
                   result["slot_floor_ms"] - result["baseline_rtt_ms"]))
    print(describe("inside-out floor - outside-in floor",
                   result["slot_floor_inside_out_ms"] - result["slot_floor_outside_in_ms"]))
    print("measured PoPs:", result["pop"].value_counts().to_dict())
    unreachable = result["estimated_rtt_ms"].isna().sum()
    if unreachable:
        print(f"{unreachable} time steps without a path to the measured PoP")

def slot_steps(unix_s, steps):
    """{slot: (first, middle, last) step} for every 15 s slot the steps cover."""
    by_slot = {}
    for i in steps:
        by_slot.setdefault(int(starlink_slot(unix_s[i])), []).append(i)
    middle = lambda slot: slot * NETWORK_UPDATE_INTERVAL + SLOT_OFFSET_S + NETWORK_UPDATE_INTERVAL / 2
    return {slot: (idx[0], min(idx, key=lambda i: abs(unix_s[i] - middle(slot))), idx[-1])
            for slot, idx in by_slot.items()}


def stable_graph(tg, first, middle, last, pop):
    """Graph in the middle of the slot, without aircraft and feeder links that are
    missing at its first or last step (laser and ground links don't change)."""
    G = tg.graph(middle, pop=pop)
    def present(i):
        return ({frozenset((AIRCRAFT, f"sat:{s}")) for _, s in tg.aircraft_links[i]}
                | {frozenset((f"gw:{g}", f"sat:{s}")) for g, s in tg.feeder_links[i]})
    keep = present(first) & present(last)
    G.remove_edges_from([(u, v) for u, v, kind in G.edges(data="type")
                         if kind in ("aircraft", "feeder") and frozenset((u, v)) not in keep])
    return G

def plot_comparison(result, out_png, offset_ms=0, dpi=150):
    """Static PNG of measured RTT, the slot floor, the model estimate + offset_ms and the
    distance baseline, with the aircraft latitude below if it is known.

    result    -- the table compare() returns, or the path of a pickle holding it
    out_png   -- where to save the PNG
    offset_ms -- fixed delay added to the model estimate (the pickle should use offset 0)
    dpi       -- resolution of the PNG
    """
    if isinstance(result, str):
        result = pd.read_pickle(result)
    time = pd.to_datetime(result["unix_s"], unit="s", utc=True)
    with_latitude = result["aircraft_lat_deg"].notna().any()
    fig, axes = plt.subplots(2 if with_latitude else 1, 1, sharex=True, squeeze=False,
                             figsize=(14, 7 if with_latitude else 5),
                             gridspec_kw=dict(height_ratios=[3, 1] if with_latitude else [1]))
    ax = axes[0, 0]

    # Measurements, floor, model and baseline
    if result["inside_out_rtt_ms"].notna().any():
        ax.scatter(time, result["inside_out_rtt_ms"], s=2, alpha=0.4, color=COLORS["inside_out"],
                   label="Measured RTT, inside-out", rasterized=True)
    ax.scatter(time, result["measured_rtt_ms"], s=2, alpha=0.4, color=COLORS["outside_in"],
               label="Measured RTT, outside-in", rasterized=True)
    ax.step(time, result["slot_floor_ms"], where="post", lw=1.2, color=COLORS["floor"],
            label=f"{FLOOR_QUANTILE:.0%} quantile per 15 s slot")
    ax.step(time, result["estimated_rtt_ms"] + offset_ms, where="post", lw=1.5, color=COLORS["estimate"],
            label=f"Model: fastest path + {offset_ms:g} ms")
    if result["baseline_rtt_ms"].notna().any():
        ax.plot(time, result["baseline_rtt_ms"], lw=1.2, ls="-.", color=COLORS["baseline"],
                label=f"Baseline: {BASELINE_INTERCEPT_MS:g} ms + {BASELINE_SLOPE_MS_PER_KM * 1000:g} ms per 1,000 km")

    # Keep rare spikes from flattening everything else
    measured = result["measured_rtt_ms"].dropna()
    if not measured.empty:
        ax.set_ylim(0, 1.1 * max(np.percentile(measured, 99), np.nanmax(result["estimated_rtt_ms"] + offset_ms)))
    ax.set_ylabel("RTT (ms)")
    ax.grid(axis="y", color="#eeeeee")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=3, frameon=False, markerscale=4)

    # Aircraft latitude
    if with_latitude:
        lat_ax = axes[1, 0]
        lat_ax.step(time, result["aircraft_lat_deg"], where="post", color="#555555", lw=1.5)
        lat_ax.axhline(55, color="#999999", lw=1, ls="--")
        lat_ax.set_ylabel("Latitude (°)")
        lat_ax.grid(axis="y", color="#eeeeee")

    # A dotted line and the PoP code wherever the PoP changes (none where it is unknown)
    changes = (result["pop"] != result["pop"].shift()) & result["pop"].notna()
    for n, (t, pop) in enumerate(zip(time[changes], result["pop"][changes])):
        for a in axes[:, 0]:
            a.axvline(t, color="black", lw=0.8, ls=":")
        ax.text(t, 0.98 - 0.06 * (n % 2), f" {pop}", transform=ax.get_xaxis_transform(),
                va="top", ha="left", fontsize=9)

    bottom = axes[-1, 0]
    bottom.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz="UTC"))
    bottom.set_xlabel("Time (UTC)")
    for a in axes[:, 0]:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_png, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_png}")