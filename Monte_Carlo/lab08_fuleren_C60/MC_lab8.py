import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))  # ścieżki względem folderu skryptu
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D

plt.style.use('seaborn-v0_8-muted')

def plot_energy(filename='energy.dat'):
    data = np.loadtxt(filename)
    iterations = data[:, 0]
    energy = data[:, 1]
    beta = data[:, 2]

    fig, ax1 = plt.subplots(figsize=(10, 6))

    ax1.set_xlabel('Iteracja')
    ax1.set_ylabel('E [eV]', color='teal')
    ax1.plot(iterations, energy, color='teal', label='E')
    ax1.tick_params(axis='y', labelcolor='teal')
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.set_ylim(-450, 200)

    ax2 = ax1.twinx()
    color = 'orangered'
    ax2.set_ylabel('Beta (1/kT)', color=color)
    ax2.plot(iterations, beta, color=color, linestyle=':', alpha=0.9, label='Beta')
    ax2.tick_params(axis='y', labelcolor=color)

    fig.tight_layout()
    plt.show()

def plot_r_sr(filename='energy.dat'):
    data = np.loadtxt(filename)
    iterations = data[:, 0]
    r_sr = data[:, 3]

    fig, ax1 = plt.subplots(figsize=(10, 6))

    ax1.set_xlabel('Iteracja')
    ax1.set_ylabel('$r_{sr}$ [Å]', color='chocolate')
    ax1.plot(iterations, r_sr, color='chocolate', label='$r_{sr}$')
    ax1.tick_params(axis='y', labelcolor='chocolate')
    ax1.grid(True, linestyle='--', alpha=0.6)

def plot_pcf(filename='pcf_final.dat'):
    data = np.loadtxt(filename)
    r = data[:, 0]
    gr = data[:, 1]

    plt.figure(figsize=(10, 5))
    plt.plot(r, gr, color='mediumorchid', linewidth=2)
    plt.fill_between(r, gr, color='mediumorchid', alpha=0.2)
    plt.xlabel('r [Å]')
    plt.ylabel('RDF')
    plt.xlim(0,7)
    plt.grid(axis='y', alpha=0.3)
    plt.show()


def plot_atoms_3d(filename='atoms_positions_c60.dat'):

    data = np.loadtxt(filename)
    x, y, z = data[:, 0], data[:, 1], data[:, 2]
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(x, y, z, c='black', s=100, alpha=0.9)

    coords = np.vstack((x, y, z)).T
    cutoff = 1.8
    for i in range(len(coords)):
        for j in range(i+1, len(coords)):
            dist = np.linalg.norm(coords[i] - coords[j])
            if dist < cutoff:
                ax.plot(
                    [coords[i][0], coords[j][0]],
                    [coords[i][1], coords[j][1]],
                    [coords[i][2], coords[j][2]],
                    color='gray',
                    linewidth=1
                )


    plt.show()

def plot_binding_energy(filename='results_summary.dat'):
    data = np.loadtxt(filename, skiprows=1)

    n = data[:, 0]
    Eb = data[:, 2]

    plt.figure(figsize=(8, 5))
    plt.plot(n, Eb, 'o-', color='purple', linewidth=2)
    plt.xlabel('N')
    plt.ylabel('Eb [eV/atom]')
    plt.grid(True)
    plt.show()

if __name__ == "__main__":

    plot_energy()
    plot_r_sr()
    plot_pcf()
    plot_atoms_3d("final_positions_zad3.dat")
    plot_binding_energy()