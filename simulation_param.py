# Constants
EARTH_RADIUS_KM = 6378.137
WGS84_A_KM = EARTH_RADIUS_KM
WGS84_E2 = 6.69437999014e-3
UNIX_EPOCH_JD = 2440587.5

# For discarding satellites not in a shell
MAX_TLE_AGE_DAYS = 7.0
MAX_ECCENTRICITY = 0.002                # operational Starlinks are near-circular
LOW_ALTITUDE_KM = 400.0                 # Below this altitude only direct-to-cell satellites (v2 mini) operate
DIRECT_TO_CELL_VERSIONS = {"v2 mini"}
YOUNG_REVS = 1500                       # ~100 days after launch at ~15.5 rev/day
MAX_CHANGE_STABLE_ALT_KM = 10.0         # Satellites with a varying altitude more than this (per week) are discarded

# Same slot = closer than this and moving together. Discard as a backup satellite
SLOT_DISTANCE_KM = 50.0
SLOT_REL_SPEED_KM_S = 0.1         # different planes cross at ~0.5 km/s or more

# For clustering satellites in shells based on alitude and inclination
SHELL_MIN_SATELLITES = 60               # above the size of one launch batch
SHELL_INCLINATION_TOL_DEG = 0.01
SHELL_ALTITUDE_TOL_KM = 3.0

SHELL_SPLIT_INCLINATION_GAP_DEG = SHELL_INCLINATION_TOL_DEG     # a gap larger than this between neighbouring values starts a new shell
SHELL_SPLIT_ALTITUDE_GAP_KM = 2 * SHELL_ALTITUDE_TOL_KM

# Cluster into planes
PLANE_SPLIT_RAAN_GAP_DEG = 0.5 # RAAN gap that separates two orbital planes
PLANE_SPLIT_INCLINATION_GAP_DEG = 0.05  # merged planes from 53.0° and 53.2° separate
PLANE_SPLIT_ALTITUDE_GAP_KM = 3.0
MIN_PLANE_SATELLITES = 4                # smaller "planes" = satellites in transit

# ISL links
MAX_INTER_ISL_REL_SPEED_KM_S = 1.0      # inter-plane ISLs only between satellites moving almost in parallel
MAX_HEADING_DIFF_DEG = 20.0             # inter-plane partners must fly in nearly the same direction

# Feeder links
MIN_GW_ELEV_DEG = 25.0                  # default minimum elevation for a gateway-satellite feeder link
MAX_PER_GW = 10                         # default maximum satellites connected to a single GW, if not included in kml file
FEEDER_LINK_RADIUS_KM = 1000            # only include feeder links to GWs within this distance from PoP to reduce simulation time

# Network params
NETWORK_UPDATE_INTERVAL = 15.0              # s, gateways reselect their satellites at this interval
LASER_VERSIONS = {"v1.5", "v2 mini", "v3"}  # v1.0 has no lasers

# Visualisation
FRAME_MS = 100                          #playback time per frame [ms]
FRAME_STEP = 1                          #animate every n-th second

# Others
VERSION_ORDER = ["v0.9", "v1.0", "v1.5", "v2 mini", "v3", "unknown"] # Order in which versions are printed
HOP_SLACK = 5   #per time step, only keep nodes on aircraft-PoP paths with at most this many hops more than the fewest

# ------Variable Parameters for Analysis-----------------------------------
MAX_LINK_RANGE_KM = 4500.0          # Longest link accepted (keeps the line of sight well above the atmosphere)
MIN_AIRCRAFT_ELEV_DEG = 25.0        # minimum elevation for an aircraft-satellite link
FIXED_OFFSET_MS = 0                 # constand added offset
REMOVE_UNCERTAIN_GWS = True         # only include confirmed GWs

# A shell is kept if it falls inside any range. None keeps all shells. (min_alt_km, max_alt_km, min_inc_deg, max_inc_deg).
AIRCRAFT_SHELLS = None # None is all sats, [(0, 1000, 60, 120)] is polar sats