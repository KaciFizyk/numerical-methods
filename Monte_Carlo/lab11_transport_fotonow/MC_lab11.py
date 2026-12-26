import numpy as np
import matplotlib.pyplot as plt
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))

file = "zad2a_abs.dat"

dane = np.loadtxt(file)

x_indices = np.unique(dane[:, 0]).astype(int)
y_indices = np.unique(dane[:, 1]).astype(int)
nx = len(x_indices)
ny = len(y_indices)

absorption = np.zeros((nx, ny))
for line in dane:
    i = int(line[0])
    j = int(line[1])
    absorption[i, j] = line[2] 

plt.figure(figsize=(8, 6))
wykres = plt.imshow(absorption.T, cmap='hot', origin='lower', aspect='auto')
pasek_kolorow = plt.colorbar(wykres)
pasek_kolorow.set_label('absorpcja energii', rotation=270, labelpad=15)
plt.xlabel('x')
plt.ylabel('y')
plt.savefig("zad11_8.png", dpi=300, bbox_inches="tight")

plt.show()

