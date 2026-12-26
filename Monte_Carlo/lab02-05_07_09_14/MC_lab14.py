import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from numba import njit

@njit
def p(r, a, c):
    if r < 0:
        return 0.0
    psi = (1.0 + c * r) * np.exp(-a * r)
    return (r**2) * (psi**2)

@njit
def eloc(r, a, c):
    numerator = -a**2 * c * r**2 + (-a**2 + 4*a*c - 2*c)*r + 2*a - 2*c - 2
    denominator = 2*c * r**2 + 2*r
    if abs(denominator) < 1e-15:
        return 0.0
    return numerator / denominator

@njit
def vqmc_map_simulation(a, c, delta_r, N):
    
    energies = np.zeros(N)
    r_current = 1.0  
    p_current = p(r_current, a, c)
    
    U1 = np.random.uniform(0, 1, N)
    U2 = np.random.uniform(0, 1, N)
    
    for i in range(N):
        r_new = r_current + delta_r * (2 * U1[i] - 1)
        if r_new >= 0:
            p_new = p(r_new, a, c)
            p_acc = min(p_new / p_current if p_current > 0 else 1.0, 1.0)
            if U2[i] < p_acc:
                r_current = r_new
                p_current = p_new
        energies[i] = eloc(r_current, a, c)
        
    energy_mean = np.mean(energies)
    energy_var = np.var(energies)
    sigma_mean = np.sqrt(energy_var / N)
    return energy_mean, sigma_mean

@njit
def vqmc_histogram_simulation(a, c, delta_r, N):
    
    energies = np.zeros(N)
    positions = np.zeros(N)
    r_current = 1.0  
    p_current = p(r_current, a, c)
    
    U1 = np.random.uniform(0, 1, N)
    U2 = np.random.uniform(0, 1, N)
    
    for i in range(N):
        r_new = r_current + delta_r * (2 * U1[i] - 1)
        if r_new >= 0:
            p_new = p(r_new, a, c)
            p_acc = min(p_new / p_current if p_current > 0 else 1.0, 1.0)
            if U2[i] < p_acc:
                r_current = r_new
                p_current = p_new
        energies[i] = eloc(r_current, a, c)
        positions[i] = r_current
        
    energy_mean = np.mean(energies)
    energy_var = np.var(energies)
    sigma_mean = np.sqrt(energy_var / N)
    return energy_mean, sigma_mean, positions


N = 10**5
delta_r = 0.1

a_vals = np.arange(0.3, 1.2 + 0.001, 0.02)
c_vals = np.arange(-0.7, 0.3 + 0.001, 0.02)

energy_matrix = np.zeros((len(c_vals), len(a_vals)))
sigma_matrix = np.zeros((len(c_vals), len(a_vals)))

for idx_c, c in enumerate(tqdm(c_vals, desc="Postęp obliczeń mapy")):
    for idx_a, a in enumerate(a_vals):
        E_m, sig_m = vqmc_map_simulation(a, c, delta_r, N)
        energy_matrix[idx_c, idx_a] = E_m
        sigma_matrix[idx_c, idx_a] = sig_m

log_sigma_matrix = np.log10(sigma_matrix + 1e-20)

fig, axs = plt.subplots(1, 3, figsize=(18, 5))
extent = [a_vals[0], a_vals[-1], c_vals[0], c_vals[-1]]

# energia średnia
im0 = axs[0].imshow(energy_matrix, extent=extent, origin='lower', aspect='auto', cmap='plasma')
axs[0].set_xlabel('a')
axs[0].set_ylabel('c')
fig.colorbar(im0, ax=axs[0])

# odchylenie standardowe
im1 = axs[1].imshow(sigma_matrix, extent=extent, origin='lower', aspect='auto', cmap='plasma')
axs[1].set_xlabel('a')
axs[1].set_ylabel('c')
fig.colorbar(im1, ax=axs[1])

# przeskalowane odchylenie standardowe
im2 = axs[2].imshow(log_sigma_matrix, extent=extent, origin='lower', aspect='auto', cmap='plasma')
axs[2].set_xlabel('a')
axs[2].set_ylabel('c')
axs[2].legend()
fig.colorbar(im2, ax=axs[2])

plt.tight_layout()
plt.show()



# stan 100
r_max = 8
M = 200

_, _, pos_100 = vqmc_histogram_simulation(a=1.0, c=0.0, delta_r=delta_r, N=10**6)
pos_100 = pos_100[pos_100 <= r_max]

plt.figure(figsize=(8, 5))
counts, bin_edges = np.histogram(pos_100, bins=M, range=(0, r_max), density=True)
bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
plt.plot(bin_centers, counts, label=f'MC: $n=10^{{{int(np.log10(10**6))}}}$', color='#27BA8E', lw=1.5)

r_exact = np.linspace(0, r_max, 500)
psi_100_exact = 2.0 * np.exp(-r_exact)
p_100_exact = (r_exact**2) * (psi_100_exact**2)

plt.plot(r_exact, p_100_exact, 'k--', label='teoretyczny')
plt.title(r'Rozkład radialny $r^2|\Psi_{100}(r)|^2$')
plt.xlabel('$r  [a_b]$')
plt.legend()
plt.show()


# stan 200

N_values = [10**6, 10**7, 10**8]
r_max_200 = 14
colors = ['#B330DB', '#3058DB', '#E60E88']

plt.figure(figsize=(8, 5))

for idx, N_val in enumerate(N_values):
    _, _, pos_200 = vqmc_histogram_simulation(a=0.5, c=-0.5, delta_r=delta_r, N=N_val)
    pos_200 = pos_200[pos_200 <= r_max_200]
    
    counts, bin_edges = np.histogram(pos_200, bins=M, range=(0, r_max_200), density=True)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    plt.plot(bin_centers, counts, label=f'MC: $n=10^{{{int(np.log10(N_val))}}}$', color=colors[idx], lw=1.5)

r_exact_200 = np.linspace(0, r_max_200, 500)
psi_200_exact = (1.0 / (2.0 * np.sqrt(2.0))) * (2.0 - r_exact_200) * np.exp(-r_exact_200 / 2.0)
p_200_exact = (r_exact_200**2) * (psi_200_exact**2)

plt.plot(r_exact_200, p_200_exact, 'k--', label='teoretyczny', lw=2)
plt.title(r'Rozkład radialny $r^2|\Psi_{200}(r)|^2$')
plt.xlabel('$r  [a_b]$')
plt.legend()
plt.show()