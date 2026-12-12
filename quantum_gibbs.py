# two-qubit gibbs state simulation
# run: python quantum_gibbs.py
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')  # save plots without a display
import matplotlib.pyplot as plt

I = np.eye(2)
X = np.array([[0., 1.], [1., 0.]])
Z = np.diag([1., -1.])
H = -np.kron(Z, Z) - 0.5 * (np.kron(X, I) + np.kron(I, X))
E, V = np.linalg.eigh(H)  # columns hold energy eigenvectors
EXACT_E = np.array([-np.sqrt(2), -1., 1., np.sqrt(2)])


def gibbs_state(T):
    if not np.isfinite(T) or T <= 0:
        raise ValueError('Temperature must be positive and finite')
    # shift by the ground energy to avoid overflow
    weights = np.exp(-(E - E[0]) / T)
    p = weights / weights.sum()
    rho = V @ np.diag(p) @ V.conj().T
    return rho, p


def theoretical_energy(T):
    # analytical mean energy from the exact spectrum
    b = 1.0 / np.asarray(T)
    a = np.sqrt(2.0)
    return -(a*np.sinh(a*b) + np.sinh(b)) / (np.cosh(a*b) + np.cosh(b))


def main():
    out = Path(__file__).resolve().parent / 'results'
    out.mkdir(exist_ok=True)
    T_grid = np.geomspace(0.01, 100., 401)
    avg, populations = [], []
    trace_errors, herm_errors, min_eigs = [], [], []
    comm_errors, weighted_errors = [], []

    # compute thermal states and check their properties
    for T in T_grid:
        rho, p = gibbs_state(T)
        energy = np.trace(rho @ H).real
        avg.append(energy)
        populations.append(p)
        trace_errors.append(abs(np.trace(rho)-1))
        herm_errors.append(np.max(np.abs(rho-rho.conj().T)))
        min_eigs.append(np.linalg.eigvalsh(rho).min())
        comm_errors.append(np.max(np.abs(H @ rho - rho @ H)))
        weighted_errors.append(abs(energy-p @ E))
    avg, populations = np.array(avg), np.array(populations)
    theory = theoretical_energy(T_grid)
    theory_weights = np.exp(-(EXACT_E[None, :] - EXACT_E[0]) / T_grid[:, None])
    theory_p = theory_weights / theory_weights.sum(axis=1, keepdims=True)

    # compare the simulation against theory
    metrics = {
        'max spectrum error': np.max(np.abs(E-EXACT_E)),
        'max energy error vs closed form': np.max(np.abs(avg-theory)),
        'max population error vs analytic spectrum': np.max(np.abs(populations-theory_p)),
        'max trace error': max(trace_errors),
        'max Hermiticity residual (entrywise)': max(herm_errors),
        'minimum density matrix eigenvalue': min(min_eigs),
        'max commutator residual (entrywise)': max(comm_errors),
        'max energy error vs weighted sum': max(weighted_errors),
        'minimum successive energy increment': np.diff(avg).min(),
    }
    tol = 1e-12
    assert np.max(np.abs(E-EXACT_E)) < tol
    assert np.max(np.abs(avg-theory)) < tol
    assert np.max(np.abs(populations-theory_p)) < tol
    assert max(trace_errors) < tol and max(herm_errors) < tol
    assert min(min_eigs) >= -tol and max(comm_errors) < tol
    assert max(weighted_errors) < tol and np.diff(avg).min() >= -tol
    assert np.allclose(populations.sum(axis=1), 1, atol=tol, rtol=0)
    assert np.all(populations >= 0)

    # save validation results and numerical data
    lines = ['Hamiltonian:\n'+str(H), 'Energy eigenvalues: '+str(E),
             'Validation (absolute tolerance 1e-12): PASS']
    lines += [f'{name}: {value:.6e}' for name, value in metrics.items()]
    lines.append('\nT, average energy, energy populations (ascending energy)')
    for T in [0.01, 0.1, 0.5, 1., 2., 5., 10., 100.]:
        rho, p = gibbs_state(T)
        lines.append(f'{T:6g}  {np.trace(rho@H).real: .9f}  '+ ' '.join(f'{x:.9f}' for x in p))
    summary = '\n'.join(lines)+'\n'
    print(summary)
    (out/'validation.txt').write_text(summary, encoding='utf-8')
    with (out/'thermal_data.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['temperature','average_energy','analytical_energy','p0','p1','p2','p3'])
        writer.writerows(zip(T_grid, avg, theory, *populations.T))
    # analytical markers overlap the numerical curve
    fig, ax = plt.subplots(figsize=(7.1, 3.15), layout='constrained')
    ax.semilogx(T_grid, avg, lw=2.5, label='Numerical density matrix')
    ax.semilogx(T_grid[::20], theory[::20], 'o', ms=3.5, mfc='none', label='Analytical prediction')
    ax.axhline(E[0], ls='--', color='0.45', lw=1, label='Ground-state limit')
    ax.axhline(0, ls=':', color='0.45', lw=1, label='Infinite-temperature limit')
    ax.set(xlabel=r'Temperature $T$ ($k_B=1$)', ylabel=r'Average energy $\langle H\rangle$')
    ax.grid(alpha=.22)
    ax.legend(fontsize=8, loc='center right')
    fig.savefig(out/'energy.pdf')
    fig.savefig(out/'energy.png', dpi=180)
    plt.close(fig)

    # energy eigenstate populations
    fig, ax = plt.subplots(figsize=(7.1, 3.15), layout='constrained')
    for i, label in enumerate([r'$E_0=-\sqrt{2}$', r'$E_1=-1$', r'$E_2=1$', r'$E_3=\sqrt{2}$']):
        ax.semilogx(T_grid, populations[:, i], lw=2, label=label)
    ax.axhline(.25, color='0.45', ls=':', lw=1, label='Uniform limit')
    ax.set(xlabel=r'Temperature $T$ ($k_B=1$)', ylabel='Energy eigenstate probability', ylim=(-.025, 1.04))
    ax.grid(alpha=.22)
    ax.legend(fontsize=8, loc='center right')
    fig.savefig(out/'populations.pdf')
    fig.savefig(out/'populations.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()
