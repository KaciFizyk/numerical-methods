import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))  # ścieżki względem folderu skryptu
import numpy as np
import matplotlib.pyplot as plt

# wczytanie danych
data_zad1 = np.loadtxt(r"wyniki_lab6_zad1_100000.txt")
data_zad2 = np.loadtxt(r"wyniki_lab6_zad2_omega100_Ra01.txt")

time = data_zad1[:, 0]
Dxx = data_zad1[:, 1]
Dyy = data_zad1[:, 2]
Dxy = data_zad1[:, 3]

plt.figure()
plt.plot(time, Dxx, label="Dxx", color="red")
plt.plot(time, Dyy, label="Dyy", color="blue")
plt.plot(time, Dxy, label="Dxy", color="green")
plt.xlabel("czas")
plt.ylabel("D")
plt.legend()
plt.grid()
plt.show()


t = data_zad2[:, 0]
n = data_zad2[:, 1]


plt.figure()
plt.plot(t, n, label="n")
plt.xlabel("czas")
plt.ylabel("n")
plt.grid()
plt.show()


data_zad2_xy = np.loadtxt('snap_t_zad2_omega100_Ra01_10.txt')
x, y = data_zad2_xy[:, 0], data_zad2_xy[:, 1]

fig, ax = plt.subplots(figsize=(6, 6))

ax.scatter(x, y, s=3, color='black', label='Cząstki')

# brzeg - okrąg
circle_r = plt.Circle((0, 0), 5, color='red', fill=False, linestyle='--')
ax.add_patch(circle_r)

# absorbent
circle_a = plt.Circle((3, 0), 0.1, color='blue', fill=False, label='Absorbent')
ax.add_patch(circle_a)

circle_z = plt.Circle((-4.5, 0), 0.1, color='green', fill=False, label='Źródło')
ax.add_patch(circle_z)
# ax.plot(-4.5, 0, 'go', label='Źródło')

ax.set_xlim(-6, 6)
ax.set_ylim(-6, 6)
ax.set_aspect('equal')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.show()