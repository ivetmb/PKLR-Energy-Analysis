import argparse
from itertools import combinations
from Bio.PDB import PDBParser, NeighborSearch
from Bio.PDB.Polypeptide import is_aa


def find_interface(chain1, chain2, cutoff):
    """Identify residues at the interface between two chains."""

    atoms1 = [
        atom for atom in chain1.get_atoms()
        if is_aa(atom.get_parent(), standard=True)
        and atom.element != "H"
    ]

    atoms2 = [
        atom for atom in chain2.get_atoms()
        if is_aa(atom.get_parent(), standard=True)
        and atom.element != "H"
    ]

    # Create an efficient spatial search for chain 2
    search = NeighborSearch(atoms2)

    residues1 = set()
    residues2 = set()

    # Find atoms within the selected distance
    for atom1 in atoms1:
        nearby_atoms = search.search(
            atom1.coord, cutoff, level="A"
        )

        for atom2 in nearby_atoms:
            residues1.add(atom1.get_parent())
            residues2.add(atom2.get_parent())

    return residues1, residues2


def format_residues(residues):
    """Return a sorted list of residue names and numbers."""

    return ", ".join(
        f"{res.resname}{res.id[1]}"
        for res in sorted(residues, key=lambda r: r.id)
    )


def main():

    parser = argparse.ArgumentParser(
        description="Protein-protein interface detection"
    )

    parser.add_argument("pdb_file")
    parser.add_argument("--cutoff", type=float, default=6.0)

    args = parser.parse_args()

    # Load the protein structure
    pdb_parser = PDBParser(QUIET=True)
    structure = pdb_parser.get_structure(
        "PKLR", args.pdb_file
    )

    model = structure[0]
    chains = list(model.get_chains())

    print(f"Distance cutoff: {args.cutoff} A")

    # Analyse every possible pair of chains
    for chain1, chain2 in combinations(chains, 2):

        residues1, residues2 = find_interface(
            chain1, chain2, args.cutoff
        )

        print(f"\nInterface {chain1.id}-{chain2.id}")

        print(f"Chain {chain1.id}: {len(residues1)} residues")
        print(format_residues(residues1))

        print(f"Chain {chain2.id}: {len(residues2)} residues")
        print(format_residues(residues2))

        print(f"Total: {len(residues1) + len(residues2)}")


if __name__ == "__main__":
    main()
