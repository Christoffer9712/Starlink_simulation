"""Render an animated globe of a flight and the Starlink satellites around it.

Example:
    python visualize_flight.py \
        --flight QTR68T.csv --tle starlink_3le.txt \
        --gateways starlink_gateways.kml --pops pops.json \
        --start 2026-08-21T00:47:00Z --duration 900 --out flight.html
"""
import argparse

import pandas as pd

from positions_sim import build_scenario
from visualize.visualize import save_html
from underlay_graph.isl_pairs import find_intra_isl_pairs, find_inter_isl_pairs, find_all_possible_inter_isl_pairs, find_brick_wall_isl_pairs
from collections import Counter
from underlay_graph.operational import stable_satrec, non_operational_reasons#, find_shells, find_planes, print_shells, mean_altitude_km, populate_shells
from underlay_graph.plane_detection import find_planes, plot_plane_raan
from underlay_graph.util import satversion
from simulation_param import (MAX_PER_GW, LOW_ALTITUDE_KM, SHELL_MIN_SATELLITES, MAX_CHANGE_STABLE_ALT_KM, FIXED_OFFSET_MS, 
                              REMOVE_UNCERTAIN_GWS, AIRCRAFT_SHELLS, FEEDER_LINK_RADIUS_KM, HOP_SLACK, FRAME_MS, SLOT_OFFSET_S,
                              NETWORK_UPDATE_INTERVAL, FRAME_STEP, FRAME_MS)
from underlay_graph.feeder_links import find_feeder_links
from underlay_graph.ground_links import find_ground_links, pop_labels
from underlay_graph.aircraft_links import find_aircraft_links
from underlay_graph.temporal_graph import build_temporal_graph
from evaluation.compare_delay import compare, read_measurements, interactive_plot_comparison, POP_ALIASES
from underlay_graph.shell_detection import find_shells_dbscan, print_shells, plot_shell_distribution
from evaluation.compare_delay import starlink_slot

import numpy as np

# Polen default='2026-08-21T09:15:00Z', help="window start, ISO UTC (default: first flight sample)") 
# Greenland default='2026-08-21T05:47:00Z', help="window start, ISO UTC (default: first flight sample)")
# North Canada default='2026-08-21T02:47:00Z', help="window start, ISO UTC (default: first flight sample)")
# Iceland (used for saved images) default='2026-08-21T06:47:00Z', help="window start, ISO UTC (default: first flight sample)")
# Flight start default='2026-08-20T23:20:05Z', help="window start, ISO UTC (default: first flight sample)")

# Flight duration 15 hours 23 minutes

# outside_in_ping_2605:59c0:700e:d00::1_extracted.csv
# outside_in_ping_2605:59c0:700c:900::1_extracted.csv
def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--flight", default='./data/QR720_41463d81.csv', help="flight trajectory CSV")
    p.add_argument("--delay_meas", default='./data/outside_in_ping_2605:59c0:700c:900::1_extracted.csv', help="flight delay data CSV")
    p.add_argument("--delay_meas_inside_out", default='./data/ping_143.105.219.1.csv', help="inside out flight delay data CSV")
    p.add_argument("--tle", default='./data/starlink_3le_2026_08_22.txt', help="Starlink 3-line TLE file")
    p.add_argument("--tle_week_prior", default='./data/starlink_3le_2026_08_15.txt', help="Starlink 3-line TLE file")
    p.add_argument("--tle_two_week_prior", default='./data/starlink_3le_2026_08_08.txt', help="Starlink 3-line TLE file")
    p.add_argument("--gateways", default='./data/starlink_gateways.kml', help="gateway KML")
    p.add_argument("--pops", default='./data/pops.json', help="PoP JSON")
    p.add_argument("--start", default='2026-08-20T23:20:05Z', help="window start, ISO UTC (default: first flight sample)") # Greenland default='2026-08-21T05:47:00Z', help="window start, ISO UTC (default: first flight sample)")
    p.add_argument("--duration", type=int, default=0*(15*3600 + 23*60)+30, help="window length in seconds")
    p.add_argument("--chunk_s", type=int, default=1800, help="simulate in chunks of this many seconds (a multiple of 15)")
    p.add_argument("--out", default="flight_starlink.html")
    return p.parse_args()


def gateways_near_measured_pops(sc, delay_meas_csv, radius_km):
    """Gateways within radius_km (great circle) of a PoP measured in the window."""
    log = read_measurements(delay_meas_csv)
    in_window = log[(log["unix_s"] >= sc.unix_s[0]) & (log["unix_s"] <= sc.unix_s[-1])]
    measured = set(in_window["source_pop"].replace(POP_ALIASES))
    pops = sc.pops[np.isin(pop_labels(sc.pops), list(measured))]

    gw_lat, gw_lon = np.radians(sc.gateways["lat"].to_numpy()), np.radians(sc.gateways["lon"].to_numpy())
    near = np.zeros(len(sc.gateways), dtype=bool)
    for pop_lat, pop_lon in np.radians(pops[["lat", "lon"]].to_numpy()):
        a = (np.sin((gw_lat - pop_lat) / 2) ** 2
             + np.cos(gw_lat) * np.cos(pop_lat) * np.sin((gw_lon - pop_lon) / 2) ** 2)
        near |= 2 * 6371.0 * np.arcsin(np.sqrt(a)) <= radius_km
    print(f"feeder links only for {near.sum()} gateways within {radius_km:.0f} km of {sorted(measured)}")
    return sc.gateways[near].reset_index(drop=True)


def main():
    # Initialise scenarios
    a = parse_args()
    start = int(pd.Timestamp(a.start).timestamp())
    start -= (start - SLOT_OFFSET_S) % NETWORK_UPDATE_INTERVAL      # begin at a slot start, so no slot is split between chunks

    sc = build_scenario(a.flight, a.tle, a.gateways, a.pops, remove_uncertain_gws=REMOVE_UNCERTAIN_GWS,
                        start_unix=start, duration_s=1)
    print(f"{len(sc)} time steps, {len(sc.sat_names)} satellites, "
          f"{len(sc.gateways)} gateways, {len(sc.pops)} PoPs")

    snapshot = sc.snapshot(0)
    sat_names = snapshot.sat_names
    satrec_by_name = snapshot.satrec_by_name
    when = pd.to_datetime(a.start, utc=True)

    version_by_name = {s: satversion(satrec_by_name[s]) for s in sat_names}

    # Find stable sats 
    sc_week_prior = build_scenario(a.flight, a.tle_week_prior, a.gateways, a.pops, start_unix=int(pd.Timestamp('2026-08-15T00:00:00Z').timestamp()), duration_s=1)
    sc_two_week_prior = build_scenario(a.flight, a.tle_two_week_prior, a.gateways, a.pops, start_unix=int(pd.Timestamp('2026-08-08T00:00:00Z').timestamp()), duration_s=1)
    satrec_by_name_week_prior = sc_week_prior.satrec_by_name
    satrec_by_name_two_week_prior = sc_two_week_prior.satrec_by_name

    # 1. Remove unstable satellites (altitude changes last two weeks)
    stable, unstable = stable_satrec(
        satrec_by_name, [satrec_by_name_week_prior, satrec_by_name_two_week_prior], max_change_km=MAX_CHANGE_STABLE_ALT_KM)
    why = {name: "unstable altitude" for name in unstable}

    # 2. Remove satellites with non-circular orbits, with SGP4 error, or when 2 sats share a slot
    why.update(non_operational_reasons(stable, when))

    # 3. One DBSCAN pass: noise = not in a shell
    operating_satrec_by_name = {n: s for n, s in stable.items() if n not in why}
    shells, noise, sat_name_to_shell = find_shells_dbscan(
        operating_satrec_by_name, version_by_name, eps=1.0, min_samples=SHELL_MIN_SATELLITES, inc_scale=0.1, alt_scale=5.0)

    # 3b. Split the mixed 53° / 463 km shell into sub-shells with finer scales
    mixed = next((s for s in shells
                  if round(s.inclination_deg) == 53 and 460 < s.altitude_km < 465), None)
    if mixed is not None:
        mixed_sats = {n: s for n, s in operating_satrec_by_name.items()
                      if sat_name_to_shell.get(n) == mixed.label}
        sub_shells, sub_noise, sub_sat_name_to_shell = find_shells_dbscan(
            mixed_sats, version_by_name, eps=1.0, min_samples=SHELL_MIN_SATELLITES, inc_scale=0.02, alt_scale=0.8)

        shells.remove(mixed)
        shells = sorted(shells + sub_shells, key=lambda s: (s.inclination_deg, s.altitude_km))
        noise += sub_noise
        for n in sub_noise:
            del sat_name_to_shell[n]               # no longer in any shell
        sat_name_to_shell.update(sub_sat_name_to_shell)

    why.update({n: "Not in shell" for n in noise})

    assert sum(s.n_satellites for s in shells) + len(why) == len(satrec_by_name)

    # 4. Remove shells below 400 km altitude as these are for DTC and not for broadband
    dtc_labels = {s.label for s in shells if s.altitude_km < LOW_ALTITUDE_KM}
    why.update({n: "DTC shell" for n, label in sat_name_to_shell.items() if label in dtc_labels})
    bb_shells = [s for s in shells if s.altitude_km >= LOW_ALTITUDE_KM]

    assert sum(s.n_satellites for s in bb_shells) + len(why) == len(satrec_by_name)

    bb_operating_satrec_by_name = {}
    for bb_shell in bb_shells:
        satrec_in_shell = {n: s for n, s in operating_satrec_by_name.items() if sat_name_to_shell.get(n) == bb_shell.label}
        bb_operating_satrec_by_name.update(satrec_in_shell)
        planes, plane_by_name, unassigned = find_planes(satrec_in_shell, when, eps_deg=0.5, min_samples=3)
        bb_shell.planes = planes
        plot_plane_raan(bb_shell, f'RAAN_{int(bb_shell.altitude_km)}km_{int(bb_shell.inclination_deg)}deg.png')
        plot_shell_distribution(bb_shell, satrec_in_shell, version_by_name,
                                f"dist_{int(bb_shell.altitude_km)}km_{int(bb_shell.inclination_deg)}deg.png")
    print_shells(bb_shells)
    print(Counter(r.split(" (")[0] for r in why.values()))


    ground_links = find_ground_links(sc.gateways, sc.pops)
    def in_ranges(shell, ranges):
        return ranges is None or any(
            a0 <= shell.altitude_km <= a1 and i0 <= shell.inclination_deg <= i1
            for a0, a1, i0, i1 in ranges)

    selected_shells = [s for s in bb_shells if in_ranges(s, AIRCRAFT_SHELLS)]
    selected_labels = {s.label for s in selected_shells}
    selected_satrecs = {n: s for n, s in bb_operating_satrec_by_name.items()
                        if sat_name_to_shell.get(n) in selected_labels}

    results = []
    for chunk_start in range(start, start + a.duration, a.chunk_s):
        sc = build_scenario(a.flight, a.tle, a.gateways, a.pops, remove_uncertain_gws=REMOVE_UNCERTAIN_GWS,
                            start_unix=chunk_start,
                            duration_s=min(a.chunk_s, start + a.duration - chunk_start))
        when = pd.to_datetime(chunk_start, unit="s", utc=True)
        print(f"chunk {when:%H:%M}: {len(sc)} time steps")

        # Get ISLs (at the start of this chunk)
        intra_isl_pairs = find_intra_isl_pairs(selected_shells, selected_satrecs, version_by_name, when)
        inter_isl_pairs = find_all_possible_inter_isl_pairs(selected_shells, selected_satrecs, version_by_name, when)
        isl_pairs = intra_isl_pairs + inter_isl_pairs

        feeder_gateways = gateways_near_measured_pops(sc, a.delay_meas, FEEDER_LINK_RADIUS_KM)
        slot_starts = np.unique(starlink_slot(sc.unix_s)) * NETWORK_UPDATE_INTERVAL + SLOT_OFFSET_S
        sat_feeder_links = find_feeder_links(selected_satrecs, feeder_gateways, sc.unix_s,
                                             max_per_gateway=MAX_PER_GW, update_times=slot_starts)
        aircraft_links = find_aircraft_links(selected_satrecs, sc.sat_names, sc.sat_elev_from_aircraft,
                                             sc.unix_s, max_links=None, update_times=slot_starts)
        tg = build_temporal_graph(sc, aircraft_links, isl_pairs, sat_feeder_links, ground_links,
                                  hop_slack=HOP_SLACK)

        results.append(compare(sc.unix_s, (sc.unix_s[0], sc.unix_s[-1]), tg, a.delay_meas,
                               delay_meas_inside_out_csv=a.delay_meas_inside_out, k=1, every=1, sc=sc,
                               offset_ms=FIXED_OFFSET_MS))

    result = pd.concat(results, ignore_index=True)
    result.to_pickle("comparison_all.pkl")             # the full table, for the parameter analysis
    interactive_plot_comparison(result, "delay_comparison_all_io.html", k=1)

    if True:
        save_html(sc, why, intra_isl_pairs, a.out,
            inter_isl_pairs=inter_isl_pairs,
            sat_feeder_links=sat_feeder_links,
            ground_links=ground_links,
            aircraft_links=aircraft_links,
            comparison=result,
            satrec_by_name=satrec_by_name,
            bb_operating_satrec_by_name=selected_satrecs,
            version_by_name=version_by_name,
            shells=selected_shells,
            frame_step=FRAME_STEP, frame_ms=FRAME_MS)
        
        print(f"wrote {a.out}")

if __name__ == "__main__":
    main()