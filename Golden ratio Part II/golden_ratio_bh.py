#!/usr/bin/env python3
"""
Proporción Áurea en Agujeros Negros Magnéticamente Cargados con Quintaesencia
Genera gráficas y ensambla el PDF completo del desarrollo matemático.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
from scipy.optimize import brentq
import os

# ── Configuración de matplotlib ──
rcParams.update({
    'font.size': 11,
    'axes.labelsize': 12,
    'legend.fontsize': 10,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.dpi': 200,
    'savefig.dpi': 200,
    'text.usetex': False,
})

OUT = os.path.dirname(os.path.abspath(__file__))

# ══════════════════════════════════════════════════════════════════════
# PARÁMETROS FÍSICOS
# ══════════════════════════════════════════════════════════════════════
M = 1.0   # Masa del BH (unidades geométricas G=c=1)
Phi = (np.sqrt(5) - 1) / 2  # Proporción áurea ≈ 0.618034

def r_c_func(rc, M, Q, gamma):
    """Ecuación cúbica para el radio de máxima aceleración radial."""
    return gamma * rc**3 - 3 * rc**2 + 12 * M * rc - 10 * Q**2

def find_rc(M, Q, gamma):
    """Resuelve r_c numéricamente usando Brent."""
    # Buscamos en un rango amplio
    r_min = 2 * M  # apenas horizonte de Schwarzschild
    r_max = 50 * M
    try:
        return brentq(r_c_func, r_min, r_max, args=(M, Q, gamma))
    except ValueError:
        return None

# ══════════════════════════════════════════════════════════════════════
# GRÁFICA 1: Potencial efectivo V_eff para distintos parámetros
# ══════════════════════════════════════════════════════════════════════
def grafica_potencial():
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    r = np.linspace(2.5, 30, 2000)

    # Panel (a): Variando gamma (quintaesencia), Q fijo
    ax = axes[0]
    Q = 0.0
    for gamma, color, ls in [(0, '#2196F3', '-'),
                               (0.01, '#FF9800', '--'),
                               (0.03, '#F44336', '-.'),
                               (0.05, '#9C27B0', ':')]:
        V = 1/r**2 - 2*M/r**3 + Q**2/r**4 - gamma/r
        ax.plot(r, V, color=color, ls=ls, lw=2,
                label=rf'$\gamma M = {gamma:.2f}$')
    ax.set_xlabel(r'$r / M$')
    ax.set_ylabel(r'$V_{\rm eff} / L^2$')
    ax.set_title(r'(a) Variando $\gamma$, $Q = 0$')
    ax.legend(loc='upper right')
    ax.set_ylim(-0.02, 0.15)
    ax.set_xlim(2, 30)
    ax.axhline(0, color='gray', lw=0.5, ls=':')
    ax.grid(True, alpha=0.3)

    # Panel (b): Variando Q (carga), gamma fijo
    ax = axes[1]
    gamma = 0.0
    for Q_val, color, ls in [(0.0, '#2196F3', '-'),
                               (0.3, '#FF9800', '--'),
                               (0.6, '#F44336', '-.'),
                               (0.9, '#9C27B0', ':')]:
        V = 1/r**2 - 2*M/r**3 + Q_val**2/r**4 - gamma/r
        ax.plot(r, V, color=color, ls=ls, lw=2,
                label=rf'$Q/M = {Q_val:.1f}$')
    ax.set_xlabel(r'$r / M$')
    ax.set_ylabel(r'$V_{\rm eff} / L^2$')
    ax.set_title(r'(b) Variando $Q$, $\gamma = 0$')
    ax.legend(loc='upper right')
    ax.set_ylim(-0.02, 0.15)
    ax.set_xlim(2, 30)
    ax.axhline(0, color='gray', lw=0.5, ls=':')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(OUT, 'fig_potencial.png')
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'  Guardada: {path}')
    return path

# ══════════════════════════════════════════════════════════════════════
# GRÁFICA 2: Radio crítico r_c vs gamma y Q
# ══════════════════════════════════════════════════════════════════════
def grafica_rc():
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Panel (a): r_c vs gamma para distintos Q
    ax = axes[0]
    gammas = np.linspace(0, 0.08, 100)
    for Q_val, color, ls in [(0.0, '#2196F3', '-'),
                               (0.3, '#FF9800', '--'),
                               (0.6, '#F44336', '-.'),
                               (0.9, '#9C27B0', ':')]:
        rcs = []
        for g in gammas:
            rc = find_rc(M, Q_val, g)
            rcs.append(rc if rc else np.nan)
        ax.plot(gammas, np.array(rcs), color=color, ls=ls, lw=2,
                label=rf'$Q/M = {Q_val:.1f}$')
    ax.axhline(4*M, color='gray', ls=':', lw=1, label=r'$r_c = 4M$ (Schwarzschild)')
    ax.set_xlabel(r'$\gamma M$')
    ax.set_ylabel(r'$r_c / M$')
    ax.set_title(r'(a) $r_c$ vs $\gamma$')
    ax.legend(loc='upper left', fontsize=9)
    ax.grid(True, alpha=0.3)

    # Panel (b): r_c vs Q para distintos gamma
    ax = axes[1]
    Qs = np.linspace(0, 1.5, 100)
    for gamma, color, ls in [(0.0, '#2196F3', '-'),
                               (0.02, '#FF9800', '--'),
                               (0.05, '#F44336', '-.'),
                               (0.08, '#9C27B0', ':')]:
        rcs = []
        for q in Qs:
            rc = find_rc(M, q, gamma)
            rcs.append(rc if rc else np.nan)
        ax.plot(Qs, np.array(rcs), color=color, ls=ls, lw=2,
                label=rf'$\gamma M = {gamma:.2f}$')
    ax.axhline(4*M, color='gray', ls=':', lw=1, label=r'$r_c = 4M$')
    ax.set_xlabel(r'$Q / M$')
    ax.set_ylabel(r'$r_c / M$')
    ax.set_title(r'(b) $r_c$ vs $Q$')
    ax.legend(loc='upper left', fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(OUT, 'fig_rc.png')
    fig.savefig(path)
    plt.close(fig)
    print(f'  Guardada: {path}')
    return path

# ══════════════════════════════════════════════════════════════════════
# GRÁFICA 3: Deformación Δ de la proporción áurea
# ══════════════════════════════════════════════════════════════════════
def grafica_delta():
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Coeficientes de la expansión perturbativa
    c_gamma = 28 / (3 * np.sqrt(5)) - 4  # ≈ 0.1743
    c_Q2 = 5 / (48 * np.sqrt(5)) - 1/16  # ≈ -0.0159

    # Panel (a): Δ vs gamma
    ax = axes[0]
    gammas = np.linspace(0, 0.1, 200)
    for q2_val, color, ls in [(0.0, '#2196F3', '-'),
                                (0.1, '#FF9800', '--'),
                                (0.5, '#F44336', '-.'),
                                (1.0, '#9C27B0', ':')]:
        Delta = c_gamma * gammas + c_Q2 * q2_val
        ax.plot(gammas, Delta, color=color, ls=ls, lw=2,
                label=rf'$Q^2/M^2 = {q2_val:.1f}$')
    ax.axhline(0, color='gray', ls=':', lw=1)
    ax.set_xlabel(r'$\gamma M$')
    ax.set_ylabel(r'$\Delta$')
    ax.set_title(r'(a) Deformación vs $\gamma$')
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)

    # Panel (b): Δ vs Q^2
    ax = axes[1]
    q2s = np.linspace(0, 2.0, 200)
    for gamma, color, ls in [(0.0, '#2196F3', '-'),
                               (0.02, '#FF9800', '--'),
                               (0.05, '#F44336', '-.'),
                               (0.08, '#9C27B0', ':')]:
        Delta = c_gamma * gamma + c_Q2 * q2s
        ax.plot(q2s, Delta, color=color, ls=ls, lw=2,
                label=rf'$\gamma M = {gamma:.2f}$')
    ax.axhline(0, color='gray', ls=':', lw=1)
    ax.set_xlabel(r'$Q^2 / M^2$')
    ax.set_ylabel(r'$\Delta$')
    ax.set_title(r'(b) Deformación vs $Q^2$')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(OUT, 'fig_delta.png')
    fig.savefig(path)
    plt.close(fig)
    print(f'  Guardada: {path}')
    return path

# ══════════════════════════════════════════════════════════════════════
# GRÁFICA 4: Aceleración radial ddot{r} vs r
# ══════════════════════════════════════════════════════════════════════
def grafica_aceleracion():
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    r = np.linspace(2.5, 20, 2000)

    # Panel (a): Variando gamma
    ax = axes[0]
    Q = 0.0
    for gamma, color, ls in [(0, '#2196F3', '-'),
                               (0.02, '#FF9800', '--'),
                               (0.05, '#F44336', '-.')]:
        acc = 2/r**3 - 6*M/r**4 + 4*Q**2/r**5 - gamma/r**2
        ax.plot(r, acc, color=color, ls=ls, lw=2,
                label=rf'$\gamma M = {gamma:.2f}$')
    ax.axvline(4*M, color='gray', ls=':', lw=1, label=r'$r_c = 4M$')
    ax.set_xlabel(r'$r / M$')
    ax.set_ylabel(r'$\ddot{r} / L^2$')
    ax.set_title(r'(a) Aceleración radial, $Q = 0$')
    ax.legend(loc='upper right')
    ax.set_ylim(-0.01, 0.04)
    ax.grid(True, alpha=0.3)

    # Panel (b): Variando Q
    ax = axes[1]
    gamma = 0.0
    for Q_val, color, ls in [(0.0, '#2196F3', '-'),
                               (0.3, '#FF9800', '--'),
                               (0.6, '#F44336', '-.')]:
        acc = 2/r**3 - 6*M/r**4 + 4*Q_val**2/r**5 - gamma/r**2
        ax.plot(r, acc, color=color, ls=ls, lw=2,
                label=rf'$Q/M = {Q_val:.1f}$')
    ax.axvline(4*M, color='gray', ls=':', lw=1, label=r'$r_c = 4M$')
    ax.set_xlabel(r'$r / M$')
    ax.set_ylabel(r'$\ddot{r} / L^2$')
    ax.set_title(r'(b) Aceleración radial, $\gamma = 0$')
    ax.legend(loc='upper right')
    ax.set_ylim(-0.01, 0.04)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(OUT, 'fig_aceleracion.png')
    fig.savefig(path)
    plt.close(fig)
    print(f'  Guardada: {path}')
    return path

# ══════════════════════════════════════════════════════════════════════
# GRÁFICA 5: Trayectorias de fotones (plano r-φ)
# ══════════════════════════════════════════════════════════════════════
def trayectoria_foton(M, Q, gamma, b, phi_range=np.pi):
    """Integra la geodésica nula dr/dφ = ± (b/r²) / sqrt(B(r)/r² - 1/b² + ...)."""
    def integrand(r, b, M, Q, gamma):
        B = 1 - 2*M/r + Q**2/r**2 - gamma*r
        u = 1/r
        du_dphi_sq = B / (b**2) - u**2 + 2*M*u**3 - Q**2*u**4 + gamma*u
        if du_dphi_sq < 0:
            return None
        return 1.0 / (r * np.sqrt(du_dphi_sq))

    phis = np.linspace(-phi_range, phi_range, 5000)
    rs = []
    r = 50.0 * M  # empezamos lejos
    dphi = phis[1] - phis[0]

    for phi in phis:
        rs.append(r)
        dr = integrand(r, b, M, Q, gamma)
        if dr is None or r < 1.5 * M or r > 100 * M:
            rs[-1] = np.nan
            break
        r_new = r + dr * dphi * (-1 if phi < 0 else 1)
        if r_new < 1.5 * M:
            rs[-1] = r
            break
        r = r_new

    rs = np.array(rs)
    xs = rs * np.cos(phis[:len(rs)])
    ys = rs * np.sin(phis[:len(rs)])
    return xs, ys


def grafica_trayectorias():
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    configs = [
        (0.0, 0.0, 'Schwarzschild'),
        (0.0, 0.05, 'Con quintaesencia'),
        (0.5, 0.0, 'Con carga magnética'),
    ]

    for ax, (Q, gamma, title) in zip(axes, configs):
        # Calcular r_c y b_Phi
        rc = find_rc(M, Q, gamma)
        if rc is None:
            ax.set_title(title + ' (sin solución)')
            continue

        # b_Phi^2
        B_rc = 1 - 2*M/rc + Q**2/rc**2 - gamma*rc
        b_Phi = rc / np.sqrt(B_rc)

        # Schwarzschild para comparar
        rc_s = 4*M
        b_Phi_s = np.sqrt(32) * M

        # Trayectoria con b_Phi (golden ratio)
        xs, ys = trayectoria_foton(M, Q, gamma, b_Phi, phi_range=2*np.pi)

        # Trayectoria de referencia (Schwarzschild golden)
        if Q == 0 and gamma == 0:
            xs_ref = None
        else:
            xs_ref, ys_ref = trayectoria_foton(M, 0, 0, b_Phi_s, phi_range=2*np.pi)

        theta = np.linspace(0, 2*np.pi, 100)

        # Horizonte aproximado
        if Q == 0 and gamma == 0:
            r_h = 2*M
        elif gamma == 0:
            r_h = M + np.sqrt(M**2 - Q**2) if Q < M else 0
        else:
            r_h = 2*M  # aproximación

        if r_h > 0:
            ax.plot(r_h * np.cos(theta), r_h * np.sin(theta),
                    'k-', lw=1, alpha=0.5)
            ax.fill(r_h * np.cos(theta), r_h * np.sin(theta),
                    color='gray', alpha=0.2)

        if xs_ref is not None:
            ax.plot(xs_ref, ys_ref, 'gray', ls='--', lw=1, alpha=0.5,
                    label='Schwarzschild')

        ax.plot(xs, ys, '#2196F3', lw=1.5,
                label=rf'$b_\Phi = {b_Phi/M:.2f}M$')

        ax.set_aspect('equal')
        ax.set_title(title, fontsize=11)
        ax.set_xlabel(r'$x/M$')
        ax.set_ylabel(r'$y/M$')
        ax.legend(loc='upper right', fontsize=8)
        ax.set_xlim(-15, 15)
        ax.set_ylim(-15, 15)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(OUT, 'fig_trayectorias.png')
    fig.savefig(path)
    plt.close(fig)
    print(f'  Guardada: {path}')
    return path

# ══════════════════════════════════════════════════════════════════════
# GRÁFICA 6: Superficie de contorno de Δ(γ, Q²)
# ══════════════════════════════════════════════════════════════════════
def grafica_contorno():
    fig, ax = plt.subplots(figsize=(8, 6))

    c_gamma = 28 / (3 * np.sqrt(5)) - 4
    c_Q2 = 5 / (48 * np.sqrt(5)) - 1/16

    gammas = np.linspace(0, 0.1, 200)
    q2s = np.linspace(0, 2.0, 200)
    G, Q2 = np.meshgrid(gammas, q2s)
    Delta = c_gamma * G + c_Q2 * Q2

    levels = np.linspace(-0.04, 0.02, 20)
    cs = ax.contourf(G, Q2, Delta, levels=levels, cmap='RdYlBu_r')
    cl = ax.contour(G, Q2, Delta, levels=[0], colors='black', linewidths=2)
    ax.clabel(cl, fmt=r'$\Delta = 0$', fontsize=10)

    cbar = plt.colorbar(cs, ax=ax, label=r'$\Delta = x - \Phi$')
    ax.set_xlabel(r'$\gamma M$', fontsize=12)
    ax.set_ylabel(r'$Q^2 / M^2$', fontsize=12)
    ax.set_title(r'Deformación de la proporción áurea: $\Delta(\gamma, Q^2)$', fontsize=13)

    # Punto de Schwarzschild
    ax.plot(0, 0, 'w*', markersize=15, markeredgecolor='black',
            label=r'Schwarzschild ($\Delta = 0$)')
    ax.legend(loc='upper right')

    plt.tight_layout()
    path = os.path.join(OUT, 'fig_contorno.png')
    fig.savefig(path)
    plt.close(fig)
    print(f'  Guardada: {path}')
    return path

# ══════════════════════════════════════════════════════════════════════
# GRÁFICA 7: Superficie de efectiva V_eff en 3D
# ══════════════════════════════════════════════════════════════════════
def grafica_3d():
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')

    rs = np.linspace(3, 25, 300)
    gammas_3d = np.linspace(0, 0.08, 80)
    R, G = np.meshgrid(rs, gammas_3d)
    V = 1/R**2 - 2*M/R**3 - G/R

    ax.plot_surface(R, G, V, cmap='viridis', alpha=0.8, edgecolor='none')
    ax.set_xlabel(r'$r / M$', fontsize=11)
    ax.set_ylabel(r'$\gamma M$', fontsize=11)
    ax.set_zlabel(r'$V_{\rm eff} / L^2$', fontsize=11)
    ax.set_title(r'Potencial efectivo $V_{\rm eff}(r, \gamma)$', fontsize=13)
    ax.view_init(elev=25, azim=135)

    plt.tight_layout()
    path = os.path.join(OUT, 'fig_3d.png')
    fig.savefig(path)
    plt.close(fig)
    print(f'  Guardada: {path}')
    return path

# ══════════════════════════════════════════════════════════════════════
# EJECUTAR TODAS LAS GRÁFICAS
# ══════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    print('Generando gráficas...')
    grafica_potencial()
    grafica_rc()
    grafica_delta()
    grafica_aceleracion()
    grafica_trayectorias()
    grafica_contorno()
    grafica_3d()
    print('Todas las gráficas generadas.')
