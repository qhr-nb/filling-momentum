"""Exact free-fermion calculations for a quarter-filled periodic t1-t2 chain.

Run with Python 3, NumPy and Matplotlib:
    python reproduce.py --output-dir results
The script writes the vector figure, a PNG preview, two CSVs, and numerical checks.
Energies are in units of t2 > 0, and the lattice spacing is one.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
import numpy as np


FILLING = 0.25
TAU = 2.0 * np.pi


def dispersion(k, ratio):
    return -2.0 * (ratio * np.cos(k) + np.cos(2.0 * k))


def closed_shell(length, ratio):
    """Fill the N lowest orbitals and verify that the two shell edges are distinct."""
    assert length % 4 == 0
    n_particles = length // 4
    energies = dispersion(TAU * np.arange(length) / length, ratio)
    order = np.argsort(energies)
    shell_gap = energies[order[n_particles]] - energies[order[n_particles - 1]]
    assert shell_gap > 1e-11, (length, ratio, shell_gap)
    occupied = np.zeros(length, dtype=bool)
    occupied[order[:n_particles]] = True
    return energies, occupied


def pocket_widths(ratio):
    """Solve equal Fermi energies and a+b = pi/4 for the two occupied intervals."""
    midpoint = np.pi * FILLING / 2.0
    offset = np.arcsin(ratio / (4.0 * np.sin(midpoint)))
    a, b = midpoint + offset, midpoint - offset
    assert 0 < b <= a and a + b < np.pi / 2.0
    np.testing.assert_allclose(dispersion(a, ratio), dispersion(np.pi-b, ratio),
                               rtol=0, atol=2e-14)
    return a, b


def thermodynamic_structure(q, ratio):
    """Connected S(q) is filling minus the circular overlap of the two seas / 2pi."""
    a, b = pocket_widths(ratio)
    pockets = [(-a, a), (np.pi-b, np.pi+b)]
    overlap = np.zeros_like(q)
    for left, right in pockets:
        for other_left, other_right in pockets:
            for winding in (-1, 0, 1):
                shift = q + winding * TAU
                overlap += np.maximum(0, np.minimum(right, other_right+shift)
                                      - np.maximum(left, other_left+shift))
    return FILLING - overlap / TAU


def finite_structure(occupied):
    """Evaluate L^-1 sum_k n_k(1-n_{k+q}) at every allowed momentum."""
    length = occupied.size
    shifts = np.arange(length // 2 + 1)
    values = [np.count_nonzero(occupied & ~np.roll(occupied, -shift)) / length
              for shift in shifts]
    return TAU * shifts / length, np.array(values)


def finite_energies(length):
    """Shift every occupied orbital one grid site and compare with the density channel."""
    energies, occupied = closed_shell(length, 0.0)
    boosted = np.roll(occupied, 1)
    particles = np.flatnonzero(boosted & ~occupied)
    holes = np.flatnonzero(occupied & ~boosted)
    assert len(particles) == len(holes) == 2
    momentum_shift = int(particles.sum() - holes.sum()) % length
    assert momentum_shift == length // 4
    twist_energy = energies[particles].sum() - energies[holes].sum()

    q_star_shift = length // 4
    target_energies = np.roll(energies, -q_star_shift)
    allowed = occupied & ~np.roll(occupied, -q_star_shift)
    density_threshold = np.min((target_energies - energies)[allowed])
    return twist_energy, density_threshold


def analytic_energies(length):
    step = TAU / length
    return 4.0*np.sqrt(2.0)*np.sin(step), 4.0*np.cos(np.pi/4.0-step)


def make_figure(out_dir, q, structure, lengths, energy_table):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.titlesize": 8.6, "axes.labelsize": 8.4,
                         "axes.linewidth": 0.7, "legend.fontsize": 7.0,
                         "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.4, 2.75))
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.20, top=0.84, wspace=0.34)
    colors = ("#21588a", "#ae4c24")
    for ax in (left, right):
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce0e3", lw=0.55)
        ax.tick_params(width=0.65, length=3)

    dense_q = np.linspace(0, np.pi, 3601)
    left.vlines(0.5, 0.205, 0.274, color="#757a7d", lw=0.75, ls=":")
    left.text(0.5, 0.288, r"$q_*$", ha="center", va="center", fontsize=8)
    for ratio, grid_values, color, linestyle, marker in zip(
        (0.0, 0.3), structure, colors, ("-", "--"), ("o", "s")
    ):
        left.plot(dense_q / np.pi, thermodynamic_structure(dense_q, ratio),
                  color=color, linestyle=linestyle, lw=1.45, label=rf"$t_1/t_2={ratio:g}$")
        sample = np.arange(0 if ratio == 0 else 29, len(q), 65)
        left.plot(q[sample] / np.pi, grid_values[sample], linestyle="none",
                  marker=marker, markerfacecolor="white", markeredgewidth=0.8,
                  color=color, ms=3.05)
    left.set(xlim=(-0.014, 1.02), ylim=(-0.009, 0.309), xlabel=r"Momentum $q/\pi$",
             ylabel=r"Connected $S(q)$", title="(a)  Equal-time density response")
    left.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "1/4", "1/2", "3/4", "1"])
    left.set_yticks([0, .1, .2, .25], ["0", "0.1", "0.2", "0.25"])
    left.legend(loc="lower center", bbox_to_anchor=(0.50, 0.035), frameon=False)

    dense_length = np.geomspace(lengths.min(), lengths.max(), 500)
    twist, density_threshold = analytic_energies(dense_length)
    right.loglog(dense_length, density_threshold, color=colors[1], lw=1.45)
    right.loglog(dense_length, twist, color=colors[0], lw=1.45)
    right.loglog(lengths, energy_table[:, 1], color=colors[1], marker="s",
                 ls="none", ms=3.5, markerfacecolor="white", markeredgewidth=.85)
    right.loglog(lengths, energy_table[:, 0], color=colors[0], marker="o",
                 ls="none", ms=3.5, markerfacecolor="white", markeredgewidth=.85)
    right.text(43, 4.3, r"Density threshold", color=colors[1], fontsize=7.2)
    right.text(64, 0.085, r"Twist $\propto L^{-1}$", color=colors[0], fontsize=7.2)
    right.set(xlim=(19, 5200), ylim=(0.005, 9), xlabel=r"Ring length $L$",
              ylabel=r"Energy $/\,t_2$", title=r"(b)  Energies at $q_*=\pi/2$, $t_1=0$")
    right.xaxis.set_major_locator(FixedLocator([24, 100, 400, 1600]))
    right.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    right.xaxis.set_minor_formatter(NullFormatter())
    right.set_yticks([0.01, 0.1, 1, 3], ["0.01", "0.1", "1", "3"])
    fig.savefig(out_dir / "two-pocket.pdf")
    fig.savefig(out_dir / "two-pocket.png", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    args = parser.parse_args()
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    length = 4104
    structure = []
    checks = []
    columns = []
    for ratio in (0.0, 0.3):
        _, occupied = closed_shell(length, ratio)
        q, grid_values = finite_structure(occupied)
        continuum = thermodynamic_structure(q, ratio)
        max_error = np.max(np.abs(grid_values - continuum))
        assert max_error < 4.0 / length
        np.testing.assert_allclose(grid_values[length//4], FILLING, atol=1e-14)
        # All occupied translates are empty on the common plateau near q*.
        a, b = pocket_widths(ratio)
        plateau = (q > 2*a) & (q < np.pi-a-b)
        np.testing.assert_allclose(grid_values[plateau], FILLING, atol=2.0/length)
        structure.append(grid_values)
        columns.extend([grid_values, continuum])
        gap_bound = 4*np.cos(2*a) - 2*np.sqrt(2)*ratio
        assert gap_bound > 0
        checks.append(f"t1/t2={ratio:.1f}, L={length}: a/pi={a/np.pi:.9f}, "
                      f"b/pi={b/np.pi:.9f}, plateau S(q*)={grid_values[length//4]:.9f}, "
                      f"max |S_L-S_inf|={max_error:.3e}, "
                      f"lower bound on density threshold/t2={gap_bound:.9f}")
    np.savetxt(out_dir / "structure.csv", np.column_stack([q/np.pi, *columns]), delimiter=",",
               header="q_over_pi,S_L_r0,S_inf_r0,S_L_r0p3,S_inf_r0p3", comments="")

    lengths = np.array([24, 40, 72, 136, 264, 520, 1032, 2056, 4104])
    energy_table = np.array([finite_energies(int(size)) for size in lengths])
    analytic = np.column_stack(analytic_energies(lengths))
    errors = np.abs(energy_table - analytic).max(axis=0)
    np.testing.assert_allclose(energy_table, analytic, rtol=4e-12, atol=1e-14)
    np.savetxt(out_dir / "energies.csv", np.column_stack([lengths, energy_table, analytic]),
               delimiter=",", header="L,twist_numeric,density_numeric,twist_exact,density_exact",
               comments="", fmt=["%d", "%.14g", "%.14g", "%.14g", "%.14g"])
    checks.append(f"L={lengths.tolist()}: max |numerical-exact| for twist, density "
                  f"energies = {errors[0]:.3e}, {errors[1]:.3e} (t2 units)")
    checks.append(f"At L={lengths[-1]}: L*twist/t2={lengths[-1]*energy_table[-1,0]:.9f}, "
                  f"target 8*pi*sqrt(2)={8*np.pi*np.sqrt(2):.9f}; "
                  f"density threshold/t2={energy_table[-1,1]:.9f}, "
                  f"target 2*sqrt(2)={2*np.sqrt(2):.9f}")
    make_figure(out_dir, q, structure, lengths, energy_table)
    report = "\n".join(checks) + "\n"
    (out_dir / "checks.txt").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
