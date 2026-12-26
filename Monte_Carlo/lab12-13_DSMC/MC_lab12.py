import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))  # ścieżki względem folderu skryptu
import numpy as np
import matplotlib.pyplot as plt

# ----------------------------- zadanie 1 --------------------------------

dane_50 = np.loadtxt("hist_zad1_krok_50_r5.dat")
dane_100 = np.loadtxt("hist_zad1_krok_100_r5.dat")
dane_500 = np.loadtxt("hist_zad1_krok_500_r5.dat")
# dane_5000 = np.loadtxt("hist_zad1_krok_5000_r6.dat")

v_50, f_50 = dane_50[:, 0], dane_50[:, 1]
v_100, f_100 = dane_100[:, 0], dane_100[:, 1]
v_500, f_500 = dane_500[:, 0], dane_500[:, 1]
# v_5000, f_5000 = dane_5000[:, 0], dane_5000[:, 1]


plt.figure(figsize=(10, 6))

plt.plot(v_50, f_50, 'o-', label="Stan nieustalony (50 kroków)", color="green", markersize=3, alpha=0.7)
plt.plot(v_100, f_100, 'o-', label="Stan nieustalony (100 kroków)", color="darkorange", markersize=3, alpha=0.7)
plt.plot(v_500, f_500, 'o-', label="Stan ustalony (500 kroków)", color="magenta", markersize=4, lw=2)
# plt.plot(v_5000, f_5000, 'o-', label="Stan ustalony (5000 kroków)", color="deeppink", markersize=5, lw=2)


masa = 40e-27  
kb = 1.38e-23
T = 300

v_teor = np.linspace(0, max(v_500), 500)
# Teoria: f(v) = (m / (kb * T)) * v * exp(-m * v^2 / (2 * kb * T))
f_teor = (masa / (kb * T)) * v_teor * np.exp(-0.5 * masa * v_teor**2 / (kb * T))
f_teor_skalowane = f_teor * (max(f_500) / max(f_teor))
plt.plot(v_teor, f_teor_skalowane, '--', label="Teoria Maxwell", color="red", lw=2)

plt.xlabel("v [m/s]")
plt.ylabel("f(v)")
plt.grid(True, linestyle=":", alpha=0.6)
plt.legend()
plt.show()


# ----------------------------- zadanie 2 --------------------------------

# dane10 = np.loadtxt("rv_zad2_krok_10_r5.dat")
# dane50 = np.loadtxt("rv_zad2_krok_50_r5.dat")
# dane500 = np.loadtxt("rv_zad2_krok_500_r5.dat")
# dane5000 = np.loadtxt("rv_zad2_krok_5000_r5.dat")

dane10 = np.loadtxt("rv_zad2_krok_10_r6.dat")
dane50 = np.loadtxt("rv_zad2_krok_50_r6.dat")
dane500 = np.loadtxt("rv_zad2_krok_500_r6.dat")


fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharex=True, sharey=True)
pliki_dane = [dane10, dane50, dane500]
tytuly = ["Krok 10", "Krok 50", "Krok 500"]

xmax = max(dane500[:, 0] * 1.0)
ymax = max(dane500[:, 1] * 1.0)

for i, dane in enumerate(pliki_dane):
    x = dane[:, 0]
    y = dane[:, 1]
    
    axes[i].scatter(x, y, s=0.3, c='green', alpha=0.3)
    axes[i].set_xlim(0, xmax)
    axes[i].set_ylim(0, ymax)
    axes[i].set_title(tytuly[i])
    axes[i].set_xlabel("x [m]")
    axes[i].grid(True, linestyle=":", alpha=0.5)

axes[0].set_ylabel("y [m]")

plt.tight_layout()

plt.savefig("ewolucja_przestrzenna_zad2_r6.png", dpi=200)
plt.show()
  


# ----------------------------- zadanie 3 --------------------------------


kroki = [10, 50, 100, 500, 1000, 2000]

dane = {}
for krok in kroki:
    dane[krok] = np.loadtxt(f"wyniki/nptv_{krok}.dat")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Temperatura
for krok in kroki:
    x = dane[krok][:, 0]
    T = dane[krok][:, 3]

    ax1.plot(x, T, marker='o', label=f"Krok {krok}")

ax1.set_title("Rozkład temperatury wzdłuż kierunku X")
ax1.set_xlabel("Położenie X [m]")
ax1.set_ylabel("Temperatura [K]")
ax1.grid(True, linestyle=":")
ax1.legend()

# Ciśnienie
for krok in kroki:
    x = dane[krok][:, 0]
    P = dane[krok][:, 2]

    ax2.plot(x, P, marker='o', label=f"Krok {krok}")

ax2.set_title("Rozkład ciśnienia wzdłuż kierunku X")
ax2.set_xlabel("Położenie X [m]")
ax2.set_ylabel("Ciśnienie [Pa]")
ax2.grid(True, linestyle=":")
ax2.legend()

plt.tight_layout()
plt.savefig("zad3b_profile_T_P.png", dpi=200)
plt.show()


dane_start = np.loadtxt("hist_zad3b_krok_50_r5.dat")
dane_koniec = np.loadtxt("hist_zad3b_krok_2000_r5.dat")

v_start, f_start = dane_start[:, 0], dane_start[:, 1]
v_koniec, f_koniec = dane_koniec[:, 0], dane_koniec[:, 1]

plt.figure(figsize=(9, 6))

plt.plot(v_start, f_start, 'o-', label="Chwila startowa", color="tab:purple", markersize=4)
plt.plot(v_koniec, f_koniec, 's-', label="Chwila końcowa (Stan ustalony)", color="tab:blue", markersize=4)

masa, kb, T_sr = 40e-27, 1.38e-23, 1000
v_teor = np.linspace(0, max(v_koniec), 500)
f_teor = (masa / (kb * T_sr)) * v_teor * np.exp(-0.5 * masa * v_teor**2 / (kb * T_sr))
f_teor_skalowane = f_teor * (max(f_koniec) / max(f_teor))
plt.plot(v_teor, f_teor_skalowane, '--', label="Teoria Maxwella-Boltzmanna", color="red", lw=2)

plt.xlabel("v [m/s]")
plt.ylabel("f(v)")
plt.grid(True, linestyle=":", alpha=0.6)
plt.legend()

plt.savefig("zad3b_rozklad_predkosci_porownanie.png", dpi=200)
plt.show()



from scipy.stats import binned_statistic_2d

wybrane_kroki = [10, 50, 100, 200, 500, 1000]
tytuly = [f"Krok {k}" for k in wybrane_kroki]


fig, axes = plt.subplots(2, 3, figsize=(16, 10), sharex=True, sharey=True)
axes_flat = axes.flatten()

dane_ref = np.loadtxt("rv_zad3_krok_500_r5.dat")
xmax = max(dane_ref[:, 0])
ymax = max(dane_ref[:, 1])

im = None

for i, krok in enumerate(wybrane_kroki):
    nazwa_pliku = f"rv_zad3_krok_{krok}_r5.dat"
        
    dane = np.loadtxt(nazwa_pliku)
    x = dane[:, 0]
    y = dane[:, 1]
    vx = dane[:, 2]
    vy = dane[:, 3]

    v_total = np.sqrt(vx**2 + vy**2)
    
    ret = binned_statistic_2d(
        x, y, v_total, 
        statistic=np.mean, 
        bins=[40, 40], 
        range=[[0, xmax], [0, ymax]]
    )
    macierz_predkosci = ret.statistic
    
    im = axes_flat[i].imshow(
        macierz_predkosci.T, 
        origin='lower', 
        cmap='inferno', 
        extent=[0, xmax, 0, ymax],
        vmin=300, vmax=1100
    )
    
    axes_flat[i].set_title(tytuly[i], fontsize=12)
    axes_flat[i].grid(True, linestyle=":", alpha=0.2)
    
    if i >= 3:
        axes_flat[i].set_xlabel("x [m]")
    if i % 3 == 0:
        axes_flat[i].set_ylabel("y [m]")
        
    


if im is not None:
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.75, pad=0.03)
    cbar.set_label("Średnia prędkość cząstek w komórce [m/s]", rotation=270, labelpad=20, fontsize=12)

plt.savefig("ewolucja_predkosci_6_map_zad3.png", dpi=250, bbox_inches='tight')
plt.show()