import matplotlib
matplotlib.use('Agg')
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

M = 1.0


def find_roots(Q, gamma):
    coeffs = [gamma, -1, 2 * M, -Q**2]
    all_roots = np.roots(coeffs)
    real_positive = sorted(
        [r.real for r in all_roots if abs(r.imag) < 1e-8 and r.real > 1e-4],
        reverse=True
    )
    return real_positive
    


def compute_roots_series(param_values, fixed_param, param_name):
    rpp, rp, rm = [], [], []
    bifurcation_indices = []

    for i, val in enumerate(param_values):
        if param_name == "Q":
            Q, gamma = val, fixed_param
        else:
            Q, gamma = fixed_param, val

        roots = find_roots(Q, gamma)
        real_roots = roots[:3]

        while len(real_roots) < 3:
            real_roots.append(np.nan)

        coeffs = [gamma, -1, 2 * M, -Q**2]
        all_roots = np.roots(coeffs)
        complex_roots = [r for r in all_roots if abs(r.imag) > 1e-8]

        rpp.append(real_roots[0])
        rp.append(real_roots[1])
        rm.append(real_roots[2])

        if len(complex_roots) > 0 and not bifurcation_indices:
            bifurcation_indices.append(i)

    return np.array(rpp), np.array(rp), np.array(rm), bifurcation_indices


def plot_r_vs_Q(ax):
    gamma_fixed = 0.08
    Q_vals = np.linspace(0, 1.15, 500)

    rpp, rp, rm, bif = compute_roots_series(Q_vals, gamma_fixed, "Q")

    Q_c_approx = Q_vals[bif[0]] if bif else 1.048

    ax.plot(Q_vals, rpp, 'b-', linewidth=1.5, label=r'$r_{++}$ (horiz. cosmológico)')
    ax.plot(Q_vals, rp, 'r-', linewidth=1.5, label=r'$r_{+}$ (horiz. eventos)')
    ax.plot(Q_vals, rm, 'g-', linewidth=1.5, label=r'$r_{-}$ (Cauchy)')

    ax.axvline(x=Q_c_approx, color='k', linestyle='--', linewidth=1, alpha=0.7,
               label=rf'$Q_c \approx {Q_c_approx:.3f}$')
    idx = bif[0] if bif else len(Q_vals) // 2
    ax.plot(Q_c_approx, rpp[idx], 'ko', markersize=6, zorder=5)
    ax.plot(Q_c_approx, rp[idx], 'ko', markersize=6, zorder=5)
    ax.plot(Q_c_approx, rm[idx], 'ko', markersize=6, zorder=5)

    ax.set_xlabel(r'$Q$', fontsize=12)
    ax.set_ylabel(r'$r$', fontsize=12)
    ax.set_title(f'(a)  $r$ vs $Q$  ($\\gamma = {gamma_fixed}$)', fontsize=13)
    ax.legend(fontsize=8, loc='upper left')
    ax.set_xlim(0, 1.15)
    ax.set_ylim(0, 6)
    ax.grid(True, alpha=0.3)


def plot_r_vs_gamma(ax):
    Q_fixed = 0.8
    gamma_vals = np.linspace(0, 0.18, 500)

    rpp, rp, rm, bif = compute_roots_series(gamma_vals, Q_fixed, "gamma")

    gamma_c_approx = gamma_vals[bif[0]] if bif else 0.1374

    ax.plot(gamma_vals, rpp, 'b-', linewidth=1.5, label=r'$r_{++}$ (horiz. cosmológico)')
    ax.plot(gamma_vals, rp, 'r-', linewidth=1.5, label=r'$r_{+}$ (horiz. eventos)')
    ax.plot(gamma_vals, rm, 'g-', linewidth=1.5, label=r'$r_{-}$ (Cauchy)')

    ax.axvline(x=gamma_c_approx, color='k', linestyle='--', linewidth=1, alpha=0.7,
               label=rf'$\gamma_c \approx {gamma_c_approx:.4f}$')
    idx = bif[0] if bif else len(gamma_vals) // 2
    ax.plot(gamma_c_approx, rpp[idx], 'ko', markersize=6, zorder=5)
    ax.plot(gamma_c_approx, rp[idx], 'ko', markersize=6, zorder=5)
    ax.plot(gamma_c_approx, rm[idx], 'ko', markersize=6, zorder=5)

    ax.set_xlabel(r'$\gamma$', fontsize=12)
    ax.set_ylabel(r'$r$', fontsize=12)
    ax.set_title(f'(b)  $r$ vs $\\gamma$  ($Q = {Q_fixed}$)', fontsize=13)
    ax.legend(fontsize=8, loc='upper right')
    ax.set_xlim(0, 0.18)
    ax.set_ylim(0, 6)
    ax.grid(True, alpha=0.3)


def plot_3d_surface(ax):
    n = 40
    Q_vals = np.linspace(0.01, 1.0, n)
    gamma_vals = np.linspace(0.001, 0.15, n)
    Q_grid, gamma_grid = np.meshgrid(Q_vals, gamma_vals)

    rpp_grid = np.full_like(Q_grid, np.nan)
    rp_grid = np.full_like(Q_grid, np.nan)
    rm_grid = np.full_like(Q_grid, np.nan)

    for i in range(n):
        for j in range(n):
            roots = find_roots(Q_grid[i, j], gamma_grid[i, j])
            if len(roots) >= 3:
                rpp_grid[i, j] = roots[0]
                rp_grid[i, j] = roots[1]
                rm_grid[i, j] = roots[2]

    ax.plot_surface(Q_grid, gamma_grid, rpp_grid, alpha=0.5, color='blue')
    ax.plot_surface(Q_grid, gamma_grid, rp_grid, alpha=0.5, color='red')
    ax.plot_surface(Q_grid, gamma_grid, rm_grid, alpha=0.5, color='green')

    roots_ref = find_roots(0.8, 0.08)
    if len(roots_ref) >= 3:
        for rr in roots_ref[:3]:
            ax.scatter([0.8], [0.08], [rr], color='black', s=40, zorder=10)

    ax.set_xlabel(r'$Q$', fontsize=11)
    ax.set_ylabel(r'$\gamma$', fontsize=11)
    ax.set_zlabel(r'$r$', fontsize=11)
    ax.set_title('(c) Superficie $r(Q, \\gamma)$', fontsize=13)
    ax.view_init(elev=25, azim=135)


def main():
    fig = plt.figure(figsize=(16, 6))

    ax1 = fig.add_subplot(1, 3, 1)
    plot_r_vs_Q(ax1)

    ax2 = fig.add_subplot(1, 3, 2)
    plot_r_vs_gamma(ax2)

    ax3 = fig.add_subplot(1, 3, 3, projection='3d')
    plot_3d_surface(ax3)

    plt.tight_layout()
    plt.savefig('horizontes_rn_quintessencia.png', dpi=200, bbox_inches='tight')
    print("Gráfico guardado como 'horizontes_rn_quintessencia.png'")


if __name__ == "__main__":
    main()
