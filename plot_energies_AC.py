import csv
import numpy as np
import matplotlib.pyplot as plt

with open('residue_total_energies_AC.csv') as file:
    rows = list(csv.DictReader(file))

fig, axes = plt.subplots(1, 2, figsize=(13, 7), sharex=True)

for ax, chain in zip(axes, ['A', 'C']):

    data = [r for r in rows if r['Chain'] == chain]

    top = sorted(
        data,
        key=lambda r: float(r['Total_allocated_energy'])
    )[:10]

    labels = [
        r['Residue_name'] + r['Residue_number']
        for r in top
    ]

    elec = [float(r['Electrostatic']) / 2 for r in top]
    vdw = [float(r['Van_der_Waals']) / 2 for r in top]
    solv = [float(r['Delta_solvation']) for r in top]
    total = [float(r['Total_allocated_energy']) for r in top]

    y = np.arange(len(top))
    w = 0.18

    ax.barh(y - 1.5*w, elec, w, label='Electrostatic')
    ax.barh(y - 0.5*w, vdw, w, label='Van der Waals')
    ax.barh(y + 0.5*w, solv, w, label='Solvation')
    ax.barh(y + 1.5*w, total, w, label='Total')

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_title(f'Chain {chain}')
    ax.set_xlabel('Allocated energy (kcal/mol)')

handles, labels = axes[0].get_legend_handles_labels()

fig.legend(handles, labels, loc='lower center', ncol=4)
fig.suptitle('A-C interface: most stabilizing residues')
fig.tight_layout(rect=[0, 0.08, 1, 0.95])

plt.savefig('AC_residue_energies.png', dpi=300)
plt.show()