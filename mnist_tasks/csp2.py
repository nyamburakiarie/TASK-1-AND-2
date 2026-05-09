import geopandas as gpd
from shapely.geometry import Polygon
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe

# ── Nairobi sub-county approximate boundaries (lon, lat) ──────────────────
# Nairobi spans roughly 36.65-37.10 E, -1.16 to -1.45 S
# Coordinates derived from known geographic positions of each sub-county

SUB_COUNTY_COORDS = {
    'Westlands': [
        (36.740, -1.230), (36.800, -1.220), (36.830, -1.240),
        (36.820, -1.280), (36.790, -1.290), (36.750, -1.270),
        (36.740, -1.230)
    ],
    'Dagoretti North': [
        (36.720, -1.270), (36.750, -1.270), (36.790, -1.290),
        (36.780, -1.320), (36.740, -1.320), (36.710, -1.300),
        (36.720, -1.270)
    ],
    'Dagoretti South': [
        (36.690, -1.300), (36.710, -1.300), (36.740, -1.320),
        (36.730, -1.360), (36.700, -1.370), (36.670, -1.340),
        (36.690, -1.300)
    ],
    'Langata': [
        (36.700, -1.370), (36.730, -1.360), (36.780, -1.370),
        (36.810, -1.400), (36.790, -1.430), (36.740, -1.440),
        (36.690, -1.420), (36.670, -1.390), (36.700, -1.370)
    ],
    'Kibra': [
        (36.760, -1.300), (36.780, -1.290), (36.810, -1.300),
        (36.820, -1.330), (36.800, -1.350), (36.770, -1.340),
        (36.750, -1.320), (36.760, -1.300)
    ],
    'Starehe': [
        (36.820, -1.270), (36.850, -1.260), (36.880, -1.270),
        (36.870, -1.300), (36.850, -1.310), (36.820, -1.300),
        (36.820, -1.270)
    ],
    'Kamukunji': [
        (36.840, -1.260), (36.870, -1.255), (36.900, -1.260),
        (36.895, -1.285), (36.870, -1.295), (36.845, -1.285),
        (36.840, -1.260)
    ],
    'Makadara': [
        (36.850, -1.295), (36.880, -1.285), (36.920, -1.290),
        (36.920, -1.320), (36.890, -1.335), (36.855, -1.325),
        (36.850, -1.295)
    ],
    'Mathare': [
        (36.840, -1.240), (36.870, -1.230), (36.900, -1.235),
        (36.905, -1.260), (36.875, -1.260), (36.845, -1.255),
        (36.840, -1.240)
    ],
    'Ruaraka': [
        (36.870, -1.215), (36.910, -1.210), (36.940, -1.215),
        (36.945, -1.245), (36.910, -1.250), (36.870, -1.245),
        (36.870, -1.215)
    ],
    'Kasarani': [
        (36.880, -1.175), (36.930, -1.165), (36.970, -1.175),
        (36.975, -1.215), (36.940, -1.220), (36.900, -1.215),
        (36.875, -1.210), (36.880, -1.175)
    ],
    'Roysambu': [
        (36.810, -1.170), (36.860, -1.165), (36.890, -1.170),
        (36.895, -1.210), (36.860, -1.215), (36.820, -1.210),
        (36.810, -1.170)
    ],
    'Embakasi North': [
        (36.900, -1.245), (36.945, -1.240), (36.985, -1.250),
        (36.985, -1.285), (36.950, -1.295), (36.910, -1.285),
        (36.900, -1.245)
    ],
    'Embakasi West': [
        (36.850, -1.320), (36.890, -1.310), (36.930, -1.315),
        (36.935, -1.350), (36.900, -1.360), (36.860, -1.355),
        (36.845, -1.330), (36.850, -1.320)
    ],
    'Embakasi Central': [
        (36.890, -1.290), (36.930, -1.285), (36.960, -1.290),
        (36.960, -1.320), (36.930, -1.330), (36.895, -1.325),
        (36.890, -1.290)
    ],
    'Embakasi East': [
        (36.940, -1.290), (36.985, -1.285), (37.020, -1.295),
        (37.025, -1.340), (36.990, -1.355), (36.945, -1.345),
        (36.935, -1.315), (36.940, -1.290)
    ],
    'Embakasi South': [
        (36.870, -1.350), (36.910, -1.345), (36.955, -1.350),
        (36.990, -1.360), (36.990, -1.400), (36.940, -1.420),
        (36.880, -1.410), (36.840, -1.390), (36.840, -1.360),
        (36.870, -1.350)
    ],
}

# Adjacency based on actual geographic boundaries
ADJACENCY = {
    'Westlands':       ['Roysambu', 'Kasarani', 'Mathare', 'Starehe', 'Kibra', 'Dagoretti North'],
    'Dagoretti North': ['Westlands', 'Kibra', 'Dagoretti South', 'Starehe'],
    'Dagoretti South': ['Dagoretti North', 'Kibra', 'Langata'],
    'Langata':         ['Dagoretti South', 'Kibra', 'Embakasi West', 'Embakasi South'],
    'Kibra':           ['Westlands', 'Dagoretti North', 'Dagoretti South', 'Langata',
                        'Starehe', 'Embakasi West'],
    'Starehe':         ['Westlands', 'Dagoretti North', 'Kibra', 'Kamukunji',
                        'Makadara', 'Embakasi West'],
    'Kamukunji':       ['Starehe', 'Mathare', 'Makadara'],
    'Makadara':        ['Starehe', 'Kamukunji', 'Embakasi West', 'Embakasi Central'],
    'Mathare':         ['Westlands', 'Roysambu', 'Ruaraka', 'Kamukunji', 'Starehe'],
    'Ruaraka':         ['Mathare', 'Roysambu', 'Kasarani', 'Embakasi North'],
    'Kasarani':        ['Westlands', 'Roysambu', 'Ruaraka', 'Embakasi North'],
    'Roysambu':        ['Westlands', 'Kasarani', 'Ruaraka', 'Mathare'],
    'Embakasi North':  ['Ruaraka', 'Kasarani', 'Embakasi Central', 'Embakasi East'],
    'Embakasi West':   ['Starehe', 'Makadara', 'Kibra', 'Langata',
                        'Embakasi Central', 'Embakasi South'],
    'Embakasi Central':['Makadara', 'Embakasi North', 'Embakasi West',
                        'Embakasi East', 'Embakasi South'],
    'Embakasi East':   ['Embakasi North', 'Embakasi Central', 'Embakasi South'],
    'Embakasi South':  ['Langata', 'Embakasi West', 'Embakasi Central', 'Embakasi East'],
}

COLOURS = ['Red', 'Green', 'Blue', 'Yellow']

COLOUR_HEX = {
    'Red':    '#E74C3C',
    'Green':  '#27AE60',
    'Blue':   '#2980B9',
    'Yellow': '#F1C40F',
}
COLOUR_EDGE = {
    'Red':    '#922B21',
    'Green':  '#1E8449',
    'Blue':   '#1A5276',
    'Yellow': '#B7950B',
}


def is_consistent(variable, colour, assignment):
    for neighbour in ADJACENCY.get(variable, []):
        if assignment.get(neighbour) == colour:
            return False
    return True


def select_unassigned_variable(remaining, assignment):
    return min(
        remaining,
        key=lambda v: sum(1 for c in COLOURS if is_consistent(v, c, assignment))
    )


def backtrack(assignment, remaining):
    if not remaining:
        return assignment
    var = select_unassigned_variable(remaining, assignment)
    rest = [v for v in remaining if v != var]
    for colour in COLOURS:
        if is_consistent(var, colour, assignment):
            assignment[var] = colour
            result = backtrack(dict(assignment), rest)
            if result is not None:
                return result
            del assignment[var]
    return None


all_variables = list(ADJACENCY.keys())
solution = backtrack({}, all_variables)

if solution is None:
    raise RuntimeError("No valid colouring found.")

colours_used = set(solution.values())
print("=" * 55)
print("  CSP SOLUTION - Nairobi Sub-County Colouring")
print("=" * 55)
for var in all_variables:
    print(f"  {var:<22} ->  {solution[var]}")
print("=" * 55)
print(f"  Colours used: {len(colours_used)}  ->  {', '.join(sorted(colours_used))}")
print("=" * 55)

violations = []
for var, neighbours in ADJACENCY.items():
    for nb in neighbours:
        if solution.get(var) == solution.get(nb):
            violations.append((var, nb))
if violations:
    print(f"  VIOLATIONS: {violations}")
else:
    print("  All constraints satisfied!")
print("=" * 55)


rows = []
for name, coords in SUB_COUNTY_COORDS.items():
    colour = solution[name]
    rows.append({
        'name':     name,
        'colour':   colour,
        'fill':     COLOUR_HEX[colour],
        'edge':     COLOUR_EDGE[colour],
        'geometry': Polygon(coords),
    })

gdf = gpd.GeoDataFrame(rows, crs='EPSG:4326')

fig, ax = plt.subplots(figsize=(14, 12))
fig.patch.set_facecolor('#0d1b2e')
ax.set_facecolor('#0d2444')

for _, row in gdf.iterrows():
    gpd.GeoDataFrame([row], geometry='geometry', crs='EPSG:4326').plot(
        ax=ax, color=row['fill'], edgecolor=row['edge'], linewidth=1.8, alpha=0.90
    )

for _, row in gdf.iterrows():
    centroid = row['geometry'].centroid
    cx, cy = centroid.x, centroid.y
    name = row['name']
    short = name.replace('Embakasi ', 'Emb.\n').replace('Dagoretti ', 'Dag.\n')
    stroke = pe.withStroke(linewidth=3, foreground='black')
    ax.text(cx, cy, short, fontsize=6.5, fontweight='bold', color='white',
            ha='center', va='center', fontfamily='monospace',
            path_effects=[stroke])

legend_patches = [
    mpatches.Patch(facecolor=COLOUR_HEX[c], edgecolor=COLOUR_EDGE[c],
                   linewidth=1.5, label=c)
    for c in sorted(colours_used)
]
leg = ax.legend(
    handles=legend_patches, loc='lower left', framealpha=0.9,
    facecolor='#0d1b2e', edgecolor='#2a4a6e', labelcolor='white',
    fontsize=11, title=f'Colours Used: {len(colours_used)}', title_fontsize=10,
)
leg.get_title().set_color('#f59e0b')

sol_lines = ['SUB-COUNTY  |  COLOUR']
sol_lines.append('-' * 26)
for var in all_variables:
    sol_lines.append(f'{var:<20}  {solution[var]}')
sol_lines.append('-' * 26)
sol_lines.append(f'Colours used: {len(colours_used)}')
ax.text(1.01, 1.0, '\n'.join(sol_lines),
        transform=ax.transAxes, fontsize=6.5, fontfamily='monospace',
        color='#aac4e0', verticalalignment='top',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='#0d1b2e',
                  edgecolor='#2a4a6e', alpha=0.95))

ax.set_xlim(36.62, 37.10)
ax.set_ylim(-1.47, -1.13)
ax.set_xlabel('Longitude (E)', color='#4a7ab5', fontsize=10)
ax.set_ylabel('Latitude (S)',  color='#4a7ab5', fontsize=10)
ax.tick_params(colors='#4a7ab5', labelsize=8)
for spine in ax.spines.values():
    spine.set_edgecolor('#2a4a6e')

ax.set_title(
    'Nairobi Sub-County Map Colouring  -  Constraint Satisfaction Program\n'
    f'Backtracking + MRV Heuristic  |  17 Sub-Counties  |  Colours Used: {len(colours_used)}',
    fontsize=13, color='white', pad=16, fontweight='bold',
)

plt.tight_layout()
plt.savefig('nairobi_csp_map.png', dpi=180, bbox_inches='tight',
            facecolor=fig.get_facecolor())
print("\nMap saved to: nairobi_csp_map.png")
plt.show()