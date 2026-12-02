"""
isl_pairs.py

Likely intra-plane laser ISLs: each laser-capable satellite links to its
neighbours ahead and behind in the same orbital plane.

Usage:
    planes, plane_by_name, unassigned = find_planes(satrec_in_shell, when)
    shell.planes = planes                      # for every shell
    pairs = find_intra_isl_pairs(shells, satrec_by_name, version_by_name, when)
"""
import numpy as np

from simulation_param import MAX_LINK_RANGE_KM
from underlay_graph.util import to_julian
from scipy.spatial import cKDTree

LASER_VERSIONS = {"v1.5", "v2 mini", "v3"}       # v1.0 has no lasers


def find_intra_isl_pairs(shells, satrec_by_name, version_by_name, when):
    """Return [(name_a, name_b), ...] for likely intra-plane laser ISLs, each pair once."""
    jd, fr = to_julian(when)
    pairs = []
    for shell in shells:
        for plane in shell.planes:
            lasers = [n for n in plane.sat_names if version_by_name.get(n) in LASER_VERSIONS]
            pairs += ring_links(lasers, satrec_by_name, jd, fr)
    return sorted(pairs)


def ring_links(names, satrec_by_name, jd, fr):
    """Order satellites along the plane and link each to the next, closing the ring."""
    pos = {}
    for n in names:
        err, r, v = satrec_by_name[n].sgp4(jd, fr)
        if not err:
            pos[n] = (np.array(r), np.array(v))
    ring = sorted(pos, key=lambda n: arg_of_latitude(*pos[n]))

    if len(ring) < 2:
        return []
    neighbours = list(zip(ring, ring[1:] + ring[:1]))     # the last one links back to the first
    if len(ring) == 2:
        neighbours = neighbours[:1]                       # don't list a-b twice
    return [tuple(sorted((a, b))) for a, b in neighbours
            if np.linalg.norm(pos[a][0] - pos[b][0]) <= MAX_LINK_RANGE_KM]


def arg_of_latitude(r, v):
    """Angle along the orbit from the ascending node, in degrees (0..360)."""
    h = np.cross(r, v)
    node = np.array([-h[1], h[0], 0.0])                   # points to the ascending node
    node /= np.linalg.norm(node)
    ahead = np.cross(h, node) / np.linalg.norm(h)         # 90° further along the orbit
    return np.degrees(np.arctan2(r @ ahead, r @ node)) % 360

# ------------------------- inter-plane ISLs --------------------------------------

MAX_HEADING_DIFF_DEG = 20.0     # inter-plane partners must fly in nearly the same direction


def find_inter_isl_pairs(shells, satrec_by_name, version_by_name, when):
    """Return [(name_a, name_b), ...] for likely inter-plane laser ISLs, each pair once.

    Every laser-capable satellite gets at most one inter-plane link (its third
    laser), to a satellite in a neighbouring plane of the same shell that flies
    in nearly the same direction, so the two stay close together. Among all
    such candidates, the shortest links are taken first.
    """
    jd, fr = to_julian(when)
    candidates = []                                       # (distance_km, name_a, name_b)
    for shell in shells:
        planes = shell.planes #[p for p in shell.planes if p.n_satellites >= MIN_PLANE_SATELLITES]
        if len(planes) < 2:
            continue
        states = [laser_states(p.sat_names, satrec_by_name, version_by_name, jd, fr)
                  for p in planes]
        for k in range(len(planes)):                      # each plane with the next one
            candidates += close_same_direction_pairs(states[k], states[(k + 1) % len(planes)])

    used, pairs = set(), []
    for _, a, b in sorted(candidates):                    # shortest first
        if a not in used and b not in used:
            used.update((a, b))
            pairs.append(tuple(sorted((a, b))))
    return sorted(pairs)


def laser_states(names, satrec_by_name, version_by_name, jd, fr):
    """{name: (position, velocity)} for the laser-capable satellites that propagate."""
    states = {}
    for n in names:
        if version_by_name.get(n) not in LASER_VERSIONS:
            continue
        err, r, v = satrec_by_name[n].sgp4(jd, fr)
        if not err:
            states[n] = (np.array(r), np.array(v))
    return states


def close_same_direction_pairs(plane_a, plane_b):
    """[(distance_km, name_a, name_b), ...] for satellite pairs from two planes that
    are within link range and fly within MAX_HEADING_DIFF_DEG of each other."""
    pairs = []
    for a, (ra, va) in plane_a.items():
        for b, (rb, vb) in plane_b.items():
            distance = np.linalg.norm(ra - rb)
            cos_heading = va @ vb / (np.linalg.norm(va) * np.linalg.norm(vb))
            if (distance <= MAX_LINK_RANGE_KM
                    and cos_heading >= np.cos(np.radians(MAX_HEADING_DIFF_DEG))):
                pairs.append((distance, a, b))
    return pairs

def find_brick_wall_isl_pairs(shells, satrec_by_name, version_by_name, when):
    """Return [(name_a, name_b), ...] for a brick-wall (honeycomb) mesh, each pair once.

    Together with the intra-plane links every laser satellite gets 3 links.
    Along each plane, satellites alternate: the even ones (in order along the
    orbit) link to the next plane, the odd ones to the previous plane. Between
    two neighbouring planes, the even satellites of one are paired with the odd
    satellites of the other: same direction of flight, shortest links first.
    """
    jd, fr = to_julian(when)
    pairs = []
    for shell in shells:
        planes = shell.planes
        if len(planes) < 2:
            continue
        states = [laser_states(p.sat_names, satrec_by_name, version_by_name, jd, fr)
                  for p in planes]
        along = [sorted(s, key=lambda n: arg_of_latitude(*s[n])) for s in states]
        for k in range(len(planes)):                      # each plane with the next one
            nxt = (k + 1) % len(planes)
            even = {n: states[k][n] for n in along[k][0::2]}       # link to the next plane
            odd = {n: states[nxt][n] for n in along[nxt][1::2]}    # link to the previous plane
            used = set()
            for _, a, b in sorted(close_same_direction_pairs(even, odd)):
                if a not in used and b not in used:
                    used.update((a, b))
                    pairs.append(tuple(sorted((a, b))))
    return sorted(pairs)

def find_all_possible_inter_isl_pairs(shells, satrec_by_name, version_by_name, when,
                                      max_range_km=MAX_LINK_RANGE_KM,
                                      max_heading_diff_deg=MAX_HEADING_DIFF_DEG,
                                      min_grazing_alt_km=80.0):
    """Return [(name_a, name_b), ...] for every inter-plane laser ISL that is
    physically possible at `when`, each pair once.

    A pair qualifies if both satellites are laser-capable, are in different
    planes of the same shell, are within max_range_km, fly within
    max_heading_diff_deg of each other, and the beam between them passes at
    least min_grazing_alt_km above the ground. A satellite can have any number
    of these links, so this gives the shortest possible path, not a realistic
    topology.
    """
    earth_radius_km = 6371.0
    jd, fr = to_julian(when)
    pairs = []
    for shell in shells:
        names, plane_of, r, v = [], [], [], []
        for plane in shell.planes:
            for n, (rn, vn) in laser_states(plane.sat_names, satrec_by_name,
                                            version_by_name, jd, fr).items():
                names.append(n)
                plane_of.append(plane.index)
                r.append(rn)
                v.append(vn)
        if len(names) < 2:
            continue
        r, v, plane_of = np.array(r), np.array(v), np.array(plane_of)

        # All pairs within range (fast with a k-d tree)
        i, j = cKDTree(r).query_pairs(max_range_km, output_type="ndarray").T

        # Nearly the same direction of flight
        cos_heading = (np.sum(v[i] * v[j], axis=1)
                       / (np.linalg.norm(v[i], axis=1) * np.linalg.norm(v[j], axis=1)))
        same_direction = cos_heading >= np.cos(np.radians(max_heading_diff_deg))

        # Beam stays above the atmosphere: closest point of the line to Earth's centre
        d = r[j] - r[i]
        t = np.clip(-np.sum(r[i] * d, axis=1) / np.sum(d * d, axis=1), 0.0, 1.0)
        lowest_km = np.linalg.norm(r[i] + t[:, None] * d, axis=1) - earth_radius_km
        above_atmosphere = lowest_km >= min_grazing_alt_km

        keep = (plane_of[i] != plane_of[j]) & same_direction & above_atmosphere
        pairs += [tuple(sorted((names[a], names[b]))) for a, b in zip(i[keep], j[keep])]
    return sorted(pairs)

