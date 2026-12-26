import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))  # ścieżki względem folderu skryptu
import numpy as np
import matplotlib.pyplot as plt

def u_xt_exact(
    x,
    t,
    t0,
    freq,
    sigma,
    R,
    G,
    L,
    C,
    Rg,
    Rl,
    length,
    number_nodes,
    n_sum_terms
):

    sigma_w = 1.0 / sigma

    Omega = 2.0 * np.pi * freq

    zakres = 4.0

    c_speed = 1.0 / np.sqrt(L * C)

    uxt_complex = 0.0 + 0.0j

    # wkłady wokół +Omega i -Omega
    for m in [-1, 1]:

        omega_min = m * Omega - zakres * sigma_w

        omega_max = m * Omega + zakres * sigma_w

        domega = (omega_max - omega_min) / number_nodes

        # całkowanie po omega
        for j in range(number_nodes + 1):

            omega = omega_min + domega * j

            vg_m = (
                (-1.0 * m)
                * 1j
                * sigma
                * np.sqrt(np.pi / 2.0)
                * np.exp(
                    -((omega - m * Omega) / sigma_w) ** 2 / 2.0
                    - 1j * (omega - m * Omega) * t0
                )
            )

            z0 = np.sqrt(
                (R + 1j * omega * L)
                / (G + 1j * omega * C)
            )

            ksi_omega = z0 / (z0 + Rg)

            zl = Rl + 0j

            Gamma_l = (zl - z0) / (zl + z0)

            Gamma_g = (Rg - z0) / (Rg + z0)

            k_omega = (
                -1j
                / c_speed
                * np.sqrt(
                    (1j * omega + R / L)
                    * (1j * omega + G / C)
                )
            )

            u0_x_omega = (
                ksi_omega
                * vg_m
                * (
                    np.exp(-1j * k_omega * x)
                    + Gamma_l
                    * np.exp(
                        -1j * k_omega * (2.0 * length - x)
                    )
                )
            )

            # ============================================
            # suma po odbiciach
            # ============================================

            u_sum_omega = 0.0 + 0.0j

            multiplier = (
                Gamma_l
                * Gamma_g
                * np.exp(-2.0j * k_omega * length)
            )

            single_term = 1.0 + 0.0j

            for ii in range(n_sum_terms + 1):

                if ii > 0:
                    single_term *= multiplier

                u_sum_omega += u0_x_omega * single_term

            # współczynnik trapezów
            if j == 0 or j == number_nodes:
                aj = 0.5
            else:
                aj = 1.0

            uxt_complex += (
                u_sum_omega
                / (2.0 * np.pi)
                * np.exp(1j * omega * t)
                * domega
                * aj
            )

    return np.real(uxt_complex)



# Parametry 

L = 0.25e-6
C = 100e-12
R = 12.5
G = 0.5e-3
l = 2.0
Rl = 12.5
Rg = 75.0

def Vg(t):
    return np.sin(2.0 * np.pi * nu * t) * np.exp(-((t-t0)**2) / (2.0*sigma**2))

nu = 1e9
t0 = 7.5e-9
sigma = 0.75e-9


R0 = np.sqrt(L / C)
c = 1.0 / np.sqrt(L * C)
mu = G / C
lambd = 0.5 * (R / L - G / C)

zeta = R0 / (R0 + Rg)
Gamma_g = (Rg - R0) / (Rg + R0)
Gamma_l = (Rl - R0) / (Rl + R0)



def mc_wave(xstart, tstart, npaths, initial_sign):

    total = 0.0

    for n in range(npaths):

        x = xstart
        t = tstart
        eta = 1.0
        sign = initial_sign

        while t > 0:

            U = np.random.rand()
            s = -np.log(U) / (lambd + mu)

            if sign == -1:

                if (x-c*s) > 0:
                    eta *= lambd / (lambd + mu)

                else:
                    s = x / c
                    total += eta*zeta*Vg(t-s)
                    eta *= Gamma_g

                x = x - c*s
                t = t - s

            elif sign == 1:

                if (x+c*s) < l:
                    eta *= lambd / (lambd + mu)

                else:
                    s = (l-x)/c
                    eta *= Gamma_l

                x = x + c*s
                t = t - s

            sign = -sign

    return total / npaths



def voltage_MC(x, t, npaths):

    f_val = mc_wave(x, t, npaths, -1)
    b_val = mc_wave(x, t, npaths, 1)

    return f_val + b_val

def voltage_exact(x, t):

    return u_xt_exact(x,t,t0,nu,sigma,R,G,L,C,Rg,Rl,l,1000,100)


t_list = np.array([10, 15, 25, 35, 50])
t_list = t_list*1e-9
npaths_list = [10**3, 10**4, 10**5]
x_values = np.linspace(0.0, l, 100)



import os
os.makedirs("plots", exist_ok=True)

for npaths in npaths_list:

    for t in t_list:
        u_values_mc = []
        u_values_ex = []
        print(f"Symulacja: t = {t:.3e} ns, npaths = {npaths}")

        for x in x_values:
            u_mc = voltage_MC(x, t, npaths)
            u_ex = voltage_exact(x, t)
            u_values_mc.append(u_mc)
            u_values_ex.append(u_ex)

        plt.figure(figsize=(8, 6))

        plt.plot(x_values, u_values_ex, label="Dokładne rozw.", color="skyblue", zorder=1)
        plt.scatter(x_values, u_values_mc, label="Monte Carlo", color="red", zorder=3, s=10)
        plt.xlabel("x [m]")
        plt.ylabel("u(x,t)")
        t_ns = t * 1e9
        plt.title(f"t = {t_ns:.0f} ns")
        plt.grid(True)
        plt.legend()
        filename = f"plots/plot_npaths_{npaths}_t_{t:.3e}.png"
        filename = filename.replace("+", "").replace(" ", "")
        plt.savefig(filename, dpi=300, bbox_inches="tight")
        plt.show(block=False)
        plt.pause(1)
        plt.close()