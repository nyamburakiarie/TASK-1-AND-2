import geopandas as gpd
from shapely.geometry import Polygon
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe

COLOURS = ['Blue', 'Red', 'Green']

COLOUR_HEX = {
    'Blue':  '#4472C4',
    'Red':   '#C0392B',
    'Green': '#27AE60',
}
COLOUR_EDGE = {
    'Blue':  '#1a4a8f',
    'Red':   '#7b1010',
    'Green': '#145a32',
}

ADJACENCY = {
    'WA':  ['NT', 'SA'],
    'NT':  ['WA', 'SA', 'QLD'],
    'SA':  ['WA', 'NT', 'QLD', 'NSW', 'VIC'],
    'QLD': ['NT', 'SA', 'NSW'],
    'NSW': ['SA', 'QLD', 'VIC', 'ACT'],
    'VIC': ['SA', 'NSW'],
    'ACT': ['NSW'],
    'TAS': [],
}

SHORT_TO_FULL = {
    'WA':  'Western Australia',
    'NT':  'Northern Territory',
    'SA':  'South Australia',
    'QLD': 'Queensland',
    'NSW': 'New South Wales',
    'VIC': 'Victoria',
    'ACT': 'ACT',
    'TAS': 'Tasmania',
}
FULL_TO_SHORT = {v: k for k, v in SHORT_TO_FULL.items()}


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
    raise RuntimeError("No valid 3-colouring exists for this map.")

print("=" * 55)
print("  CSP SOLUTION - Australia Map Colouring")
print("=" * 55)
for var in all_variables:
    print(f"  {SHORT_TO_FULL[var]:<25} ->  {solution[var]}")
print("=" * 55)

violations = []
for var, neighbours in ADJACENCY.items():
    for nb in neighbours:
        if solution[var] == solution[nb]:
            violations.append((var, nb))

if violations:
    print(f"  X {len(violations)} constraint(s) VIOLATED: {violations}")
else:
    print("  All adjacency constraints satisfied!")
print("=" * 55)


STATE_COORDS = {
    'Western Australia': [
        [113.0, -21.8], [114.1, -21.4], [114.6, -22.5], [114.0, -26.0],
        [114.2, -26.7], [115.0, -30.0], [115.7, -31.7], [115.0, -34.0],
        [117.9, -35.1], [119.5, -34.5], [122.0, -34.0], [124.0, -33.9],
        [129.0, -33.9], [129.0, -26.0], [129.0, -20.0], [129.0, -15.0],
        [125.0, -13.9], [123.5, -14.1], [122.2, -14.0], [118.5, -20.3],
        [116.0, -20.7], [113.0, -21.8],
    ],
    'Northern Territory': [
        [129.0, -15.0], [129.0, -20.0], [129.0, -26.0], [138.0, -26.0],
        [138.0, -20.0], [138.0, -16.5], [136.5, -15.6], [136.5, -13.8],
        [135.6, -12.0], [132.0, -11.3], [130.6, -11.5], [129.8, -12.6],
        [129.0, -14.2], [129.0, -15.0],
    ],
    'South Australia': [
        [129.0, -26.0], [138.0, -26.0], [141.0, -26.0], [141.0, -34.0],
        [140.9, -35.7], [139.5, -36.0], [138.5, -35.7], [137.5, -35.7],
        [136.7, -35.2], [136.0, -34.6], [135.1, -34.7], [133.5, -32.5],
        [132.0, -31.6], [130.5, -31.7], [129.0, -31.5], [129.0, -26.0],
    ],
    'Queensland': [
        [138.0, -16.5], [138.0, -20.0], [138.0, -26.0], [141.0, -26.0],
        [141.0, -29.0], [150.0, -29.0], [153.5, -27.5], [153.5, -24.0],
        [152.5, -22.1], [151.0, -23.5], [149.0, -21.0], [146.0, -18.0],
        [145.0, -15.6], [143.5, -14.5], [141.5, -13.2], [140.0, -17.5],
        [138.0, -16.5],
    ],
    'New South Wales': [
        [141.0, -29.0], [141.0, -34.0], [150.0, -37.5], [150.7, -35.0],
        [151.0, -33.5], [151.5, -30.0], [153.5, -27.5], [150.0, -29.0],
        [141.0, -29.0],
    ],
    'Victoria': [
        [141.0, -34.0], [141.0, -38.2], [143.0, -38.8], [145.3, -38.9],
        [146.5, -39.0], [148.3, -37.9], [150.0, -37.5], [141.0, -34.0],
    ],
    'ACT': [
        [148.7, -35.1], [149.4, -35.1], [149.4, -35.9],
        [148.7, -35.9], [148.7, -35.1],
    ],
    'Tasmania': [
        [144.5, -40.5], [148.5, -40.5], [148.5, -43.5],
        [144.5, -43.5], [144.5, -40.5],
    ],
}

LABEL_POS = {
    'WA':  (121.5, -25.5),
    'NT':  (133.5, -19.5),
    'SA':  (135.0, -30.0),
    'QLD': (145.5, -22.0),
    'NSW': (146.5, -32.0),
    'VIC': (144.5, -36.8),
    'ACT': (149.1, -35.5),
    'TAS': (146.5, -42.0),
}

LABEL_FONTSIZE = {
    'WA': 13, 'NT': 13, 'SA': 13, 'QLD': 13,
    'NSW': 12, 'VIC': 11, 'ACT': 7, 'TAS': 8,
}

rows = []
for full_name, coords in STATE_COORDS.items():
    short = FULL_TO_SHORT[full_name]
    colour = solution[short]
    rows.append({
        'name':     full_name,
        'short':    short,
        'colour':   colour,
        'fill':     COLOUR_HEX[colour],
        'edge':     COLOUR_EDGE[colour],
        'geometry': Polygon(coords),
    })

gdf = gpd.GeoDataFrame(rows, crs='EPSG:4326')

fig, ax = plt.subplots(figsize=(14, 11))
fig.patch.set_facecolor('#0d1b2e')
ax.set_facecolor('#0d2444')

for _, row in gdf.iterrows():
    gpd.GeoDataFrame([row], geometry='geometry', crs='EPSG:4326').plot(
        ax=ax,
        color=row['fill'],
        edgecolor=row['edge'],
        linewidth=2.2,
        alpha=0.92,
    )

for _, row in gdf.iterrows():
    short = row['short']
    lx, ly = LABEL_POS[short]
    fs = LABEL_FONTSIZE[short]
    stroke = pe.withStroke(linewidth=4, foreground='black')

    ax.text(lx, ly, short,
            fontsize=fs, fontweight='bold', color='white',
            ha='center', va='center', fontfamily='monospace',
            path_effects=[stroke])

    ax.text(lx, ly - 1.6, f'({row["colour"]})',
            fontsize=max(fs - 5, 5), color='#ffffffcc',
            ha='center', va='center', fontfamily='monospace',
            path_effects=[pe.withStroke(linewidth=2, foreground='black')])

for txt, lx, ly in [
    ('PACIFIC\nOCEAN',  156, -30),
    ('INDIAN\nOCEAN',   110, -30),
    ('SOUTHERN\nOCEAN', 130, -44),
]:
    ax.text(lx, ly, txt, fontsize=9, color='#4a7ab5',
            ha='center', va='center', style='italic', alpha=0.75)

legend_patches = [
    mpatches.Patch(facecolor=COLOUR_HEX[c], edgecolor=COLOUR_EDGE[c],
                   linewidth=1.5, label=c)
    for c in COLOURS
]
leg = ax.legend(
    handles=legend_patches,
    loc='lower left',
    framealpha=0.9,
    facecolor='#0d1b2e',
    edgecolor='#2a4a6e',
    labelcolor='white',
    fontsize=12,
    title='Colour Scheme',
    title_fontsize=11,
)
leg.get_title().set_color('white')

constraint_lines = [
    "CONSTRAINTS  (not equal adjacent)",
    "-" * 28,
    "WA  !=  NT,  SA",
    "NT  !=  WA,  SA,  QLD",
    "SA  !=  WA,  NT,  QLD,  NSW,  VIC",
    "QLD !=  NT,  SA,  NSW",
    "NSW !=  SA,  QLD, VIC,  ACT",
    "VIC !=  SA,  NSW",
    "ACT !=  NSW",
    "TAS    (no land borders)",
]
ax.text(0.01, 0.98, '\n'.join(constraint_lines),
        transform=ax.transAxes,
        fontsize=7.2, fontfamily='monospace', color='#aac4e0',
        verticalalignment='top',
        bbox=dict(boxstyle='round,pad=0.6', facecolor='#0d1b2e',
                  edgecolor='#2a4a6e', alpha=0.92))

sol_lines = ["SOLUTION"]
for var in all_variables:
    sol_lines.append(f"{SHORT_TO_FULL[var]:<22} {solution[var]}")
sol_lines.append("-" * 28)
sol_lines.append("All constraints satisfied")
ax.text(0.99, 0.01, '\n'.join(sol_lines),
        transform=ax.transAxes,
        fontsize=7, fontfamily='monospace', color='#aac4e0',
        verticalalignment='bottom', horizontalalignment='right',
        bbox=dict(boxstyle='round,pad=0.6', facecolor='#0d1b2e',
                  edgecolor='#2a4a6e', alpha=0.92))

ax.set_xlim(108, 162)
ax.set_ylim(-45, -9)
ax.set_xlabel('Longitude (E)', color='#4a7ab5', fontsize=10)
ax.set_ylabel('Latitude (S)',  color='#4a7ab5', fontsize=10)
ax.tick_params(colors='#4a7ab5', labelsize=9)
for spine in ax.spines.values():
    spine.set_edgecolor('#2a4a6e')

ax.set_title(
    'Australia Map Colouring  -  Constraint Satisfaction Program\n'
    'Backtracking Search + MRV Heuristic  |  3 Colours: Blue, Red, Green',
    fontsize=14, color='white', pad=18, fontweight='bold',
)

plt.tight_layout()
plt.savefig('australia_csp_map.png', dpi=180, bbox_inches='tight',
            facecolor=fig.get_facecolor())
print("\nMap saved to: australia_csp_map.png")
plt.show()