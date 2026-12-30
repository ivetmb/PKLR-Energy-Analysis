#!/usr/bin/env python

"""
    Initial setup a structure for Energy evaluation
"""
import argparse
import os

from Bio.PDB.PDBParser import PDBParser
from Bio.PDB.NACCESS import NACCESS_atomic
from forcefield import VdwParamset

parser = argparse.ArgumentParser(
    prog='structure_setup',
    description='basic structure setup'
)

parser.add_argument(
    '--naccess',
    action='store',
    dest='naccess_bin',
    default=os.path.dirname(os.path.abspath(__file__)) + '/soft/NACCESS/naccess',
    help='Vdw parameters'
)
parser.add_argument(
    '--vdw',
    action='store',
    dest='vdwprm_file',
    default=os.path.dirname(os.path.abspath(__file__)) + '/data/vdwprm',
    help='Vdw parameters'
)

parser.add_argument('pdbqt_file',help='Input PDBQT', type=open)

args = parser.parse_args()

print("PDBQT File:", args.pdbqt_file.name)
print("Parameters File:", args.vdwprm_file)

# loading VdW parameters
ff_params = VdwParamset(args.vdwprm_file)

parser = PDBParser(PERMISSIVE=1)
print('Parsing PDB', args.pdbqt_file.name)

# load structure from PDB file of PDB ifle handler
st = parser.get_structure('STR', args.pdbqt_file.name)

# We will use the xtra attribute in Bio.PDB.Atom to hold the new data
# Getting Charges and Atom type from PDBQT
params=[{}]

# Fix atom numbers when they do not start in 1
i = 1
for at in st.get_atoms():
    at.serial_number = i
    i += 1

for line in args.pdbqt_file:
    line = line.rstrip()
    # Skip TER records from PDBQT
    if line.find('TER') != -1:
        continue
    params.append({'charge': line[69:76], 'type': line[77:].replace(' ','')})

total_charge = 0.
for at in st.get_atoms():
    at.xtra['atom_type'] = params[at.serial_number]['type']
    at.xtra['charge'] = float(params[at.serial_number]['charge'])
    at.xtra['vdw'] = ff_params.at_types[at.xtra['atom_type']]
    total_charge += at.xtra['charge']
print(f'Total Charge: {total_charge:8.2f}')

# Calculating surfaces
# Srf goes to .xtra['EXP_NACCESS'] field
srf = NACCESS_atomic(st[0], naccess_binary=args.naccess_bin)

# Simple Example Test for atom fields. 
# Choose one atom from the PDB file. st[model][chain_id][res_number][atom_name]
print(vars(st[0]['A'][57]['N']))
print(vars(st[0]['A'][57]['N'].xtra['vdw']))


# ENERGY CALCULATION FUNCTIONS

from math import exp, sqrt


def dielectric(r):
    """Mehler-Solmajer distance-dependent dielectric."""

    return 86.9525 / (1 + 7.7839 * exp(-0.3153 * r)) - 8.5525


def electrostatic_energy(atom1, atom2):
    """Calculate electrostatic energy between two atoms."""

    r = float(atom1 - atom2)

    q1 = atom1.xtra['charge']
    q2 = atom2.xtra['charge']

    return 332.16 * q1 * q2 / (dielectric(r) * r)


def vdw_energy(atom1, atom2):
    """Calculate Lennard-Jones energy between two atoms."""

    r = float(atom1 - atom2)

    vdw1 = atom1.xtra['vdw']
    vdw2 = atom2.xtra['vdw']

    epsilon = sqrt(vdw1.eps * vdw2.eps)
    sigma = sqrt(vdw1.sig * vdw2.sig)

    return 4 * epsilon * (
        (sigma / r)**12 - (sigma / r)**6
    )


# TEST WITH TWO INTERFACE ATOMS

atom1 = st[0]['A'][442]['NH2']
atom2 = st[0]['B'][442]['NH2']

print("\nEnergy calculation test:")
print(f"Distance: {atom1 - atom2:.3f} A")
print(f"Electrostatic energy: {electrostatic_energy(atom1, atom2):.4f} kcal/mol")
print(f"Van der Waals energy: {vdw_energy(atom1, atom2):.4f} kcal/mol")


# INTERCHAIN ELECTROSTATIC AND VDW ENERGIES

import numpy as np


def chain_interaction(atoms1, atoms2, batch_size=128):
    """Calculate all interchain electrostatic and VDW energies."""

    coords1 = np.array([a.coord for a in atoms1], dtype=float)
    coords2 = np.array([a.coord for a in atoms2], dtype=float)

    charges1 = np.array([a.xtra['charge'] for a in atoms1])
    charges2 = np.array([a.xtra['charge'] for a in atoms2])

    eps1 = np.array([a.xtra['vdw'].eps for a in atoms1])
    eps2 = np.array([a.xtra['vdw'].eps for a in atoms2])

    sig1 = np.array([a.xtra['vdw'].sig for a in atoms1])
    sig2 = np.array([a.xtra['vdw'].sig for a in atoms2])

    total_elec = 0.0
    total_vdw = 0.0

    # Process atoms in batches to reduce memory usage
    for start in range(0, len(atoms1), batch_size):

        end = start + batch_size

        # Interatomic distances
        diff = coords1[start:end, None, :] - coords2[None, :, :]
        r = np.linalg.norm(diff, axis=2)

        if np.any(r == 0):
            raise ValueError("Overlapping interchain atoms detected")

        # Mehler-Solmajer dielectric
        dielectric_r = (
            86.9525 / (1 + 7.7839 * np.exp(-0.3153 * r))
            - 8.5525
        )

        # Electrostatic energies
        elec = (
            332.16
            * charges1[start:end, None]
            * charges2[None, :]
            / (dielectric_r * r)
        )

        # Good-Hope combination rules
        epsilon = np.sqrt(
            eps1[start:end, None] * eps2[None, :]
        )

        sigma = np.sqrt(
            sig1[start:end, None] * sig2[None, :]
        )

        # Lennard-Jones equation
        ratio6 = (sigma / r)**6

        vdw = 4 * epsilon * (ratio6**2 - ratio6)

        total_elec += np.sum(elec)
        total_vdw += np.sum(vdw)

    return total_elec, total_vdw


# ANALYSIS OF CHAINS A AND B
atoms_A = list(st[0]['A'].get_atoms())
atoms_B = list(st[0]['B'].get_atoms())

print("\nCalculation A-B interaction energies")

elec_AB, vdw_AB = chain_interaction(atoms_A, atoms_B)

print(f"Electrostatic energy: {elec_AB:.4f} kcal/mol")
print(f"Van der Waals energy: {vdw_AB:.4f} kcal/mol")
print(f"Direct interaction energy: {elec_AB + vdw_AB:.4f} kcal/mol")

# SOLVATION ENERGY CALCULATION

def solvation_energy(chain_ids, per_residue=False, structure=None):

    if structure is None:
        structure = st

    structure_copy = structure.copy()
    model = structure_copy[0]

    for chain in list(model.get_chains()):
        if chain.id not in chain_ids:
            model.detach_child(chain.id)

    for atom in model.get_atoms():
        atom.xtra.pop('EXP_NACCESS', None)

    NACCESS_atomic(
        model,
        naccess_binary=args.naccess_bin
    )

    energy = 0.0
    residue_energies = {}

    for residue in model.get_residues():

        key = (residue.get_parent().id, residue.id[1])
        residue_energies[key] = 0.0

        for atom in residue.get_atoms():

            if 'EXP_NACCESS' not in atom.xtra:

                if atom.element in ('H', 'D'):
                    continue

                raise ValueError(f"Missing ASA: {atom}")

            asa = float(atom.xtra['EXP_NACCESS'])
            fsrf = atom.xtra['vdw'].fsrf

            atom_energy = fsrf * asa

            energy += atom_energy
            residue_energies[key] += atom_energy

    if per_residue:
        return residue_energies

    return energy


# CALCULATE SOLVATION FOR ALL THREE STATES

print("\nCalculation solvation energies:")

solv_A = solvation_energy(['A'])
solv_B = solvation_energy(['B'])
solv_AB = solvation_energy(['A', 'B'])

delta_solv = solv_AB - solv_A - solv_B

total_AB = elec_AB + vdw_AB + delta_solv

print(f"Solvation energy A: {solv_A:.4f} kcal/mol")
print(f"Solvation energy B: {solv_B:.4f} kcal/mol")
print(f"Solvation energy AB: {solv_AB:.4f} kcal/mol")

print(f"Solvation contribution: {delta_solv:.4f} kcal/mol")

print(f"\nTotal A-B interaction energy: {total_AB:.4f} kcal/mol")

# ENERGY ANALYSIS FOR ALL CHAIN PAIRS

from itertools import combinations
import csv

# Store isolated-chain solvation energies
single_solv = {
    'A': solv_A,
    'B': solv_B,
    'C': solvation_energy(['C']),
    'D': solvation_energy(['D'])
}

# Reuse the previously calculated A-B results
results = [
    ['A-B', elec_AB, vdw_AB, delta_solv, total_AB]
]

for chain1, chain2 in combinations(['A', 'B', 'C', 'D'], 2):

    if (chain1, chain2) == ('A', 'B'):
        continue

    print(f"\nCalculating interface {chain1}-{chain2}...")

    atoms1 = list(st[0][chain1].get_atoms())
    atoms2 = list(st[0][chain2].get_atoms())

    elec, vdw = chain_interaction(atoms1, atoms2)

    solv_complex = solvation_energy([chain1, chain2])

    delta_sol = (
        solv_complex
        - single_solv[chain1]
        - single_solv[chain2]
    )

    total = elec + vdw + delta_sol

    results.append([
        f"{chain1}-{chain2}",
        elec,
        vdw,
        delta_sol,
        total
    ])


# DISPLAY RESULTS

print("\nALL INTERFACE ENERGIES (kcal/mol)")

print(f"{'Pair':<8}{'Elec':>12}{'VdW':>12}"
      f"{'Solvation':>12}{'Total':>12}")

for pair, elec, vdw, solv, total in results:
    print(f"{pair:<8}{elec:>12.4f}{vdw:>12.4f}"
          f"{solv:>12.4f}{total:>12.4f}")


# SAVE RESULTS TO CSV

with open('interaction_energies.csv', 'w', newline='') as file:

    writer = csv.writer(file)

    writer.writerow([
        'Interface',
        'Electrostatic',
        'Van_der_Waals',
        'Solvation',
        'Total'
    ])

    for row in results:
        writer.writerow(row)

print("\nResults saved to interaction_energies.csv")


# PER-RESIDUE INTERACTION ENERGIES

def residue_interaction(chain1, chain2):

    atoms2 = list(chain2.get_atoms())
    results = []

    for residue in chain1.get_residues():

        atoms1 = list(residue.get_atoms())

        elec, vdw = chain_interaction(atoms1, atoms2)

        results.append([
            chain1.id,
            residue.id[1],
            residue.resname,
            elec,
            vdw,
            elec + vdw
        ])

    return results


# Calculate contributions from both chains

results_A = residue_interaction(st[0]['A'], st[0]['B'])
results_B = residue_interaction(st[0]['B'], st[0]['A'])

residue_results = results_A + results_B


# Save results

with open('residue_energies_AB.csv', 'w', newline='') as file:

    writer = csv.writer(file)

    writer.writerow([
        'Chain',
        'Residue_number',
        'Residue_name',
        'Electrostatic',
        'Van_der_Waals',
        'Direct_energy'
    ])

    writer.writerows(residue_results)

print("Per-residue energies saved.")


# STEP 1 - INTERFACE IDENTIFICATION

from Bio.PDB import NeighborSearch
from itertools import combinations


def find_interface(chain1, chain2, cutoff):

    atoms1 = [a for a in chain1.get_atoms()
              if a.element not in ('H', 'D')]

    atoms2 = [a for a in chain2.get_atoms()
              if a.element not in ('H', 'D')]

    search = NeighborSearch(atoms2)

    residues1 = set()
    residues2 = set()

    for atom in atoms1:

        neighbours = search.search(atom.coord, cutoff)

        for neighbour in neighbours:

            residues1.add(atom.get_parent())
            residues2.add(neighbour.get_parent())

    return residues1, residues2


# Analyse all six chain pairs

for cutoff in [4.0, 6.0]:

    print(f"\nDistance cutoff: {cutoff} A")

    for c1, c2 in combinations(['A', 'B', 'C', 'D'], 2):

        res1, res2 = find_interface(
            st[0][c1], st[0][c2], cutoff
        )

        print(f"\nInterface {c1}-{c2}")
        print(f"Chain {c1}: {len(res1)} residues")
        print(f"Chain {c2}: {len(res2)} residues")
        print(f"Total: {len(res1) + len(res2)}")
        
        
# PER-RESIDUE SOLVATION ANALYSIS

solv_res_A = solvation_energy(['A'], per_residue=True)
solv_res_B = solvation_energy(['B'], per_residue=True)
solv_res_AB = solvation_energy(['A', 'B'], per_residue=True)

isolated = {**solv_res_A, **solv_res_B}

full_residue_results = []

for chain, number, name, elec, vdw, direct in residue_results:

    key = (chain, number)

    delta_solv_res = solv_res_AB[key] - isolated[key]

    total = direct / 2 + delta_solv_res

    full_residue_results.append([
        chain,
        number,
        name,
        elec,
        vdw,
        delta_solv_res,
        total
    ])


with open('residue_total_energies_AB.csv', 'w', newline='') as file:

    writer = csv.writer(file)

    writer.writerow([
        'Chain',
        'Residue_number',
        'Residue_name',
        'Electrostatic',
        'Van_der_Waals',
        'Delta_solvation',
        'Total_allocated_energy'
    ])

# COMPARISON OF DISTANCE AND ENERGY CRITERIA

print("\nDISTANCE VS ENERGY COMPARISON")

print(f"Entire interface: {total_AB:.4f} kcal/mol")

for cutoff in [4.0, 6.0, 8.0, 10.0, 12.0]:

    res1, res2 = find_interface(
        st[0]['A'], st[0]['B'], cutoff
    )

    atoms1 = [atom for res in res1
              for atom in res.get_atoms()]

    atoms2 = [atom for res in res2
              for atom in res.get_atoms()]

    elec, vdw = chain_interaction(atoms1, atoms2)

    selected = {
        (res.get_parent().id, res.id[1])
        for res in res1 | res2
    }

    solv = sum(
        row[5] for row in full_residue_results
        if (row[0], row[1]) in selected
    )

    total = elec + vdw + solv

    print(f"\nCutoff: {cutoff} A")
    print(f"Residues: {len(res1) + len(res2)}")
    print(f"Electrostatic: {elec:.4f}")
    print(f"VdW: {vdw:.4f}")
    print(f"Solvation: {solv:.4f}")
    print(f"Total: {total:.4f}")

    print(f"Net energy ratio: {100 * total / total_AB:.2f}%")
    print(f"Absolute error: {abs(total - total_AB):.4f} kcal/mol")
    with open('residue_total_energies_AB.csv', 'w', newline='') as file:

	    writer = csv.writer(file)

	    writer.writerow([
		'Chain',
		'Residue_number',
		'Residue_name',
		'Electrostatic',
		'Van_der_Waals',
		'Delta_solvation',
		'Total_allocated_energy'
	    ])

	    writer.writerows(full_residue_results)


# VERIFIED TOTALS

print("Sum of residue solvation contributions:",
      sum(row[5] for row in full_residue_results))

print("Sum of allocated residue energies:",
      sum(row[6] for row in full_residue_results))
      
# OVERLAP BETWEEN DISTANCE AND ENERGY CRITERIA

ranked = sorted(
    full_residue_results,
    key=lambda row: abs(row[6]),
    reverse=True
)

print("\nDISTANCE VS ENERGY RESIDUE OVERLAP")

for cutoff in [4.0, 6.0, 8.0, 10.0, 12.0]:

    res1, res2 = find_interface(
        st[0]['A'], st[0]['B'], cutoff
    )

    distance_set = {
        (res.get_parent().id, res.id[1])
        for res in res1 | res2
    }

    n = len(distance_set)

    energy_set = {
        (row[0], row[1])
        for row in ranked[:n]
    }

    common = distance_set & energy_set
    union = distance_set | energy_set

    overlap = 100 * len(common) / n
    jaccard = len(common) / len(union)

    print(f"\nCutoff: {cutoff} A")
    print(f"Common residues: {len(common)}/{n}")
    print(f"Overlap: {overlap:.2f}%")
    print(f"Jaccard index: {jaccard:.3f}")
    
# ALANINE SCANNING - FIRST MUTATION

keep_atoms = {
    'N', 'CA', 'C', 'O', 'OXT', 'CB',
    'H', 'H1', 'H2', 'H3', 'HA',
    'HB', 'HB1', 'HB2', 'HB3'
}

residue = st[0]['A'][454]

removed_atoms = [
    atom for atom in residue.get_atoms()
    if atom.name not in keep_atoms
]

# Direct interactions lost after mutation

lost_elec, lost_vdw = chain_interaction(
    removed_atoms,
    list(st[0]['B'].get_atoms())
)

# Create mutant structure

mutant = st.copy()

mutant_residue = mutant[0]['A'][454]

for atom in removed_atoms:
    mutant_residue.detach_child(atom.id)

# Calculate mutant binding solvation energy

mutant_delta_solv = (
    solvation_energy(['A', 'B'], structure=mutant)
    - solvation_energy(['A'], structure=mutant)
    - solv_B
)

# Energy differences

ddg_elec = -lost_elec
ddg_vdw = -lost_vdw
ddg_solv = mutant_delta_solv - delta_solv

ddg_total = ddg_elec + ddg_vdw + ddg_solv

print("\nALANINE SCANNING: A:VAL454 -> ALA")
print("Removed atoms:", [a.name for a in removed_atoms])
print(f"DDG Electrostatic: {ddg_elec:.4f}")
print(f"DDG VdW: {ddg_vdw:.4f}")
print(f"DDG Solvation: {ddg_solv:.4f}")
print(f"DDG Total: {ddg_total:.4f}")

# AUTOMATED ALANINE SCANNING

keep_atoms = {
    'N', 'CA', 'C', 'O', 'OXT', 'CB',
    'H', 'H1', 'H2', 'H3', 'HA',
    'HB', 'HB1', 'HB2', 'HB3'
}


def alanine_scan(residue, partner):

    chain = residue.get_parent().id

    removed_atoms = [
        atom for atom in residue.get_atoms()
        if atom.name not in keep_atoms
    ]

    lost_elec, lost_vdw = chain_interaction(
        removed_atoms,
        list(st[0][partner].get_atoms())
    )

    # Create mutant
    mutant = st.copy()

    mutant_residue = mutant[0][chain][residue.id]

    for atom in removed_atoms:
        mutant_residue.detach_child(atom.id)

    # Mutant binding solvation
    mutant_delta_solv = (
        solvation_energy(['A', 'B'], structure=mutant)
        - solvation_energy([chain], structure=mutant)
        - single_solv[partner]
    )

    ddg_elec = -lost_elec
    ddg_vdw = -lost_vdw
    ddg_solv = mutant_delta_solv - delta_solv

    ddg_total = ddg_elec + ddg_vdw + ddg_solv

    return ddg_elec, ddg_vdw, ddg_solv, ddg_total


# Identify interface residues

res1, res2 = find_interface(st[0]['A'], st[0]['B'], 12.0)

core1, core2 = find_interface(st[0]['A'], st[0]['B'], 6.0)

core = core1 | core2

interface_residues = sorted(
    res1 | res2,
    key=lambda r: (r.get_parent().id, r.id[1])
)

# Exclude existing alanines, glycines and terminal caps

eligible = [
    r for r in interface_residues
    if r.resname not in ('ALA', 'GLY', 'ACE', 'NME')
    and 'CB' in r
]


# Perform mutations

with open('alanine_scanning_AB.csv', 'w', newline='') as file:

    writer = csv.writer(file)

    writer.writerow([
        'Chain',
        'Residue_number',
        'Original_residue',
        'Core_interface_6A',
        'DDG_Electrostatic',
        'DDG_VdW',
        'DDG_Solvation',
        'DDG_Total'
    ])

    for i, residue in enumerate(eligible, 1):

        chain = residue.get_parent().id
        partner = 'B' if chain == 'A' else 'A'

        elec, vdw, solv, total = alanine_scan(
            residue, partner
        )

        writer.writerow([
            chain,
            residue.id[1],
            residue.resname,
            residue in core,
            elec,
            vdw,
            solv,
            total
        ])

        file.flush()

        print(
            f"{i}/{len(eligible)} "
            f"{chain}:{residue.resname}{residue.id[1]} "
            f"-> ALA: {total:.4f} kcal/mol"
        )

print("\nAlanine scanning completed.")
