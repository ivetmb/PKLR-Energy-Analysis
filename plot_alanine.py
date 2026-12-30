import csv
import matplotlib.pyplot as plt

with open('alanine_scanning_AB.csv') as file:
    rows = list(csv.DictReader(file))

fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)

for ax, chain in zip(axes, ['A', 'B']):

    data = [r for r in rows if r['Chain'] == chain]

    positions = [int(r['Residue_number']) for r in data]
    ddg = [float(r['DDG_Total']) for r in data]

    colors = ['firebrick' if e > 0 else 'steelblue'
              for e in ddg]

    ax.bar(positions, ddg, color=colors)
    ax.axhline(0, color='black', linewidth=0.8)

    ax.set_ylabel('DDG (kcal/mol)')
    ax.set_title(f'Chain {chain}')

    top = sorted(
        data,
        key=lambda r: float(r['DDG_Total']),
        reverse=True
    )[:5]

    for r in top:
        x = int(r['Residue_number'])
        y = float(r['DDG_Total'])

        ax.annotate(
            r['Original_residue'] + str(x),
            (x, y),
            rotation=90,
            fontsize=8,
            xytext=(0, 3),
            textcoords='offset points'
        )

axes[-1].set_xlabel('Residue number')

fig.suptitle('Alanine scanning - A-B interface')
fig.tight_layout()

plt.savefig('alanine_scanning_AB.png', dpi=300)
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharex=True)

for ax, chain in zip(axes, ['A', 'B']):

    data = [r for r in rows if r['Chain'] == chain]

    top = sorted(
        data,
        key=lambda r: float(r['DDG_Total']),
        reverse=True
    )[:10]

    labels = [
        r['Original_residue'] + str(r['Residue_number'])
        for r in top
    ]

    ddg = [float(r['DDG_Total']) for r in top]

    ax.barh(labels, ddg, color='firebrick')
    ax.invert_yaxis()
    ax.set_title(f'Chain {chain}')
    ax.set_xlabel('DDG (kcal/mol)')

fig.suptitle('A-B interface: alanine scanning hotspots')
fig.tight_layout()

plt.savefig('alanine_hotspots_AB.png', dpi=300)
plt.show()

