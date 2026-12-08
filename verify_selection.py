"""Run with Python 3.10+ and NumPy: python verify_selection.py."""

from fractions import Fraction
from itertools import combinations

import numpy as np


def check_endpoints(m, filling):
    """Enumerate possible limiting transfers in units of 2*pi, exactly."""
    endpoints = [
        (pocket + sign * filling / 2) / m
        for pocket in range(m) for sign in (-1, 1)
    ]
    one_pair = {(p - h) % 1 for p in endpoints for h in endpoints}
    transfers = {Fraction(0)}
    for rank in range(1, m + 1):
        transfers = {(q + change) % 1 for q in transfers for change in one_pair}
        assert (filling in transfers) == (rank == m)
    print(f"m={m}, filling={filling}: first endpoint transfer at rank {m}")


def check_local_form_factor(m, length):
    """Sum a local block's Fourier matrix element between two Slater states."""
    # One particle per pocket. Boost all occupied orbitals by one momentum step.
    centers = 2 * np.pi * np.arange(m) / m
    step = 2 * np.pi / length
    sites = np.arange(length)
    positions = np.array(list(combinations(sites, m)))
    occupations = np.zeros((len(positions), length), dtype=int)
    occupations[np.arange(len(positions))[:, None], positions] = 1
    wavefunctions = []
    for momenta in (centers, centers + step):
        orbitals = np.exp(1j * np.outer(sites, momenta)) / np.sqrt(length)
        wavefunctions.append(np.linalg.det(orbitals[positions]))
    block = occupations.copy()
    for offset in range(1, m):
        block *= np.roll(occupations, -offset, axis=1)
    fourier = np.exp(1j * m * step * sites) / np.sqrt(length)
    initial, final = wavefunctions
    density_element = np.vdot(final, (occupations @ fourier) * initial)
    block_element = np.vdot(final, (block @ fourier) * initial)
    expected = m**m * length**(0.5 - m)
    np.testing.assert_allclose(density_element, 0, atol=1e-12)
    np.testing.assert_allclose(abs(block_element), expected, rtol=1e-12)
    print(f"m={m}, L={length}: |<boost|B_Q|0>|={abs(block_element):.9g}")


def fixed_number_hamiltonians(length, count):
    """Build bare range-two hopping and the theta=pi correlated hopping."""
    configs = list(combinations(range(length), count))
    states = [sum(1 << j for j in config) for config in configs]
    index = {state: i for i, state in enumerate(states)}
    occupation = np.array([[(state >> j) & 1 for j in range(length)]
                           for state in states])
    bare = np.zeros((len(states), len(states)))
    correlated = np.zeros_like(bare)
    for column, state in enumerate(states):
        for source in configs[column]:
            target = (source + 2) % length
            if occupation[column, target]:
                continue
            low, high = sorted((source, target))
            exchange_sign = (-1) ** int(occupation[column, low + 1:high].sum())
            spectator_parity = (occupation[column, (source - 1) % length]
                                + occupation[column, (source + 3) % length]) % 2
            row = index[state ^ (1 << source) ^ (1 << target)]
            bare[row, column] = -exchange_sign
            correlated[row, column] = -exchange_sign * (-1) ** spectator_parity
    return occupation, bare + bare.T, correlated + correlated.T


def check_density_spectra(length, count=2):
    occupation, bare, correlated = fixed_number_hamiltonians(length, count)
    adjacent_pairs = (occupation * np.roll(occupation, -1, axis=1)).sum(axis=1)
    phase = (-1) ** adjacent_pairs
    np.testing.assert_array_equal(correlated, phase[:, None] * bare * phase)
    hopping = bare != 0
    assert set((correlated[hopping] / bare[hopping]).tolist()) == {-1.0, 1.0}
    energies, bare_vectors = np.linalg.eigh(bare)
    new_energies, new_vectors = np.linalg.eigh(correlated)
    np.testing.assert_allclose(energies, new_energies, atol=1e-12)
    starts = np.r_[0, 1 + np.flatnonzero(np.diff(energies) > 1e-9)]
    assert starts[1] == 1  # Unique ground state on both test rings.
    max_error = 0.0
    for mode in range(length):
        q = 2 * np.pi * mode / length
        rho = occupation @ np.exp(1j * q * np.arange(length)) / np.sqrt(length)
        weights = []
        for vectors in (bare_vectors, new_vectors):
            amplitudes = vectors.conj().T @ (rho[:, None] * vectors)
            # Trace over both energy eigenspaces to remove basis ambiguity.
            grouped = np.add.reduceat(abs(amplitudes)**2, starts, axis=0)
            weights.append(np.add.reduceat(grouped, starts, axis=1))
        max_error = max(max_error, float(np.max(abs(weights[0] - weights[1]))))
        np.testing.assert_allclose(weights[0], weights[1], atol=1e-11)
        if mode == count:
            line_weights = weights[0][:, 0]
            visible = energies[starts][line_weights > 1e-11] - energies[0]
            np.testing.assert_allclose(line_weights.sum(), count / length)
            np.testing.assert_allclose(visible, [2 * (1 - np.cos(2 * q))])
    print(f"L={length}, N={count}: max spectral-weight difference {max_error:.2e}")


if __name__ == "__main__":
    for pockets, length in ((2, 8), (3, 18)):
        check_endpoints(pockets, Fraction(pockets, length))
        check_local_form_factor(pockets, length)
    for ring_length in (8, 12):
        check_density_spectra(ring_length)
