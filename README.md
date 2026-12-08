# Local probes of the filling momentum in one-dimensional Fermi gases

[Read the manuscript (PDF)](filling-momentum.pdf)

Which measurements can see a low-energy state at the momentum fixed by particle filling? In a quarter-filled chain with two Fermi pockets, a twist excitation at that momentum has energy proportional to the inverse ring length, while the density response has a finite threshold. The paper gives an exact example, determines how many particle-hole pairs a local probe needs in a family of chains with multiple pockets, and constructs a probe that reaches this minimum.

Section 6 compares the many-body twist momentum with density and single-electron correlations in a spin-1/2 Kondo–Heisenberg chain. It uses numerical results from the cited studies at conduction-electron filling 7/8 and Kondo and Heisenberg couplings both equal to twice the hopping.

## Build the manuscript

Compile `main.tex` twice with pdfLaTeX. Keep `two-pocket.pdf` beside the source. The references and their DOI links are included in the TeX file.

```sh
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

## Reproduce the calculations

Use Python 3.10 or later with NumPy and Matplotlib. Run the following commands from the repository root.

```sh
python reproduce.py --output-dir results
python verify_selection.py
```

The first script computes the occupation-overlap curves and finite-ring energies, generates Figure 1 in vector PDF and PNG formats, and compares direct sums against the analytical results. The included `data/` directory contains the tabulated Figure 1 data and numerical checks. Energies are in units of the next-nearest-neighbor hopping, and the lattice spacing is one.

The second script checks endpoint sums and local-probe form factors for two and three pockets. It independently constructs the two correlated and uncorrelated Hamiltonians on small rings and compares their energies and density spectral weights, summed over degenerate eigenspaces. This script uses only NumPy and the Python standard library.
