import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))  # ścieżki względem folderu skryptu
import numpy as np
import matplotlib.pyplot as plt

kroki = [10, 50, 100, 500, 1000, 2000]

dane = {}
for krok in kroki:
    try:
        dane[krok] = np.loadtxt(f"wyniki/nptv_{krok}.dat")
    except FileNotFoundError:
        print(f"Pominięto krok {krok} - plik nie istnieje.")

kolory_density     = {10: "#27BEF5", 50: "#F55E27", 100: "#276CF5", 500: "#F5B027", 1000: "#0D0AAD", 2000: "#AAAD0A"}
kolory_pressure    = {10: '#AD0A8A', 50: "#0AAD2D", 100: "#D0FF00", 500: "#D61CD3", 1000: "#1CD61F", 2000: "#E5057B"}
kolory_temperature = {10: "#E50505", 50: "#05E5E5", 100: "#ED5102", 500: "#029FED", 1000: "#ED9B02", 2000: "#0254ED"}
kolory_velocity    = {10: "#00FFAE", 50: "#FF0051", 100: "#FBFF00", 500: "#0400FF", 1000: "#51FF00", 2000: "#AE00FF"}
kolory_flux        = {10: "#0400FF", 50: "#CCCF00", 100: "#8F57D9", 500: "#A1D957", 1000: "#57A3F7", 2000: "#F7AC57"}

plt.figure(figsize=(8, 5))
for krok in kroki:
    if krok in dane:
        x = dane[krok][:, 0]
        y = dane[krok][:, 1] / 1e5
        plt.plot(x, y, label=f"it={krok}", color=kolory_density[krok], lw=1.5)

plt.xlabel("x")
plt.ylabel(r"gęstość [$\times 10^5$]")
plt.grid(True, linestyle=":", alpha=0.6)
plt.xlim(0, 2.0)
plt.legend()
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))
for krok in kroki:
    if krok in dane:
        x = dane[krok][:, 0]
        y = dane[krok][:, 2] / 1e9
        plt.plot(x, y, label=f"it={krok}", color=kolory_pressure[krok], lw=1.5)

plt.xlabel("x")
plt.ylabel(r"ciśnienie [$\times 10^9$]")
plt.grid(True, linestyle=":", alpha=0.6)
plt.xlim(0, 2.0)
plt.legend()
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))
for krok in kroki:
    if krok in dane:
        x = dane[krok][:, 0]
        y = dane[krok][:, 3] / 1e4
        plt.plot(x, y, label=f"it={krok}", color=kolory_temperature[krok], lw=1.5)

plt.xlabel("x")
plt.ylabel(r"T [$\times 10^4$]")
plt.grid(True, linestyle=":", alpha=0.6)
plt.xlim(0, 2.0)
plt.legend()
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))
for krok in kroki:
    if krok in dane:
        x = dane[krok][:, 0]
        y = dane[krok][:, 4]
        plt.plot(x, y, label=f"it={krok}", color=kolory_velocity[krok], lw=1.5)

plt.xlabel("x")
plt.ylabel("V")
plt.grid(True, linestyle=":", alpha=0.6)
plt.xlim(0, 2.0)
plt.legend()
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))
for krok in kroki:
    if krok in dane:
        x = dane[krok][:, 0]
        y = dane[krok][:, 5] / 1e7
        plt.plot(x, y, label=f"it={krok}", color=kolory_flux[krok], lw=1.5)

plt.xlabel("x")
plt.ylabel(r"$j_x = \langle v_x n(x) \rangle$ [$\times 10^7$]")
plt.grid(True, linestyle=":", alpha=0.6)
plt.xlim(0, 2.0)
plt.legend()
plt.tight_layout()
plt.show()