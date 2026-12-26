import numpy as np
import matplotlib.pyplot as plt

# parametry 
nx = ny = 30
dx = 0.1

VL = 1.0
VB = -1.0
VT = -1.0
eps = 1.0

xmax = nx * dx
ymax = ny * dx
rho_max = 1.0
sigma_rho = xmax / 10

tol = 1e-6
itmax = 10000
omega = 1.8


x = np.arange(nx + 1) * dx
y = np.arange(ny + 1) * dx

X, Y = np.meshgrid(x, y, indexing='ij')

rho = rho_max * np.exp(-((X - xmax/2)**2 + (Y - ymax/2)**2) / (2 * sigma_rho**2))

def apply_boundary_conditions(V):
    # lewy
    for j in range(ny + 1):
        V[0, j] = VL * np.sin(np.pi * y[j] / ymax)
    # dolny i górny
    for i in range(nx + 1):
        V[i, 0] = VB * np.sin(np.pi * x[i] / xmax)
        V[i, ny] = VT * np.sin(np.pi * x[i] / xmax)
    # prawy
    for j in range(1, ny):
        V[nx, j] = V[nx - 1, j]



# relaksacja

Vrel = np.zeros((nx + 1, ny + 1))

apply_boundary_conditions(Vrel)

Fold = 0.0
Fnew = 0.0

for it in range(itmax):

    for i in range(1, nx):
        for j in range(1, ny):

            Vrel[i, j] = ((1-omega) * Vrel[i, j] + omega/4 * (
                    Vrel[i + 1, j] + Vrel[i - 1, j]
                    + Vrel[i, j + 1] + Vrel[i, j - 1]
                    + dx**2 / eps * rho[i, j] 
                )
            )

    for j in range(1, ny):
        Vrel[nx, j] = Vrel[nx - 1, j]

    Fold = Fnew
    Fnew = 0.0
    for i in range(1, nx):
        for j in range(1, ny):

            Ex = (Vrel[i + 1, j] - Vrel[i - 1, j]) / (2 * dx)
            Ey = (Vrel[i, j + 1] - Vrel[i, j - 1]) / (2 * dx)

            Fnew += (Ex**2+Ey**2)/2 - rho[i, j] * Vrel[i, j]

    if abs((Fnew - Fold)/Fnew) < tol:
        print("Zbiegło po iteracji: ", it)
        break

# Monte Carlo

Nchains = 100
nlength = 100
BLOCK = True


Vmc = np.zeros((nx + 1, ny + 1))
sigma_V = np.zeros((nx + 1, ny + 1))
S = np.zeros((nx + 1, ny + 1))
B = np.zeros((nx + 1, ny + 1), dtype=int)


for j in range(ny + 1):
    Vmc[0, j] = VL * np.sin(np.pi * y[j] / ymax)
    B[0, j] = 1

for i in range(nx + 1):
    Vmc[i, 0] = VB * np.sin(np.pi * x[i] / xmax)
    Vmc[i, ny] = VT * np.sin(np.pi * x[i] / xmax)

    B[i, 0] = 1
    B[i, ny] = 1


for i0 in range(1, nx):
    for j0 in range(1, ny):
        sumV1 = 0.0
        sumV2 = 0.0
        kchains = 0

        for N in range(Nchains):
            i = i0
            j = j0
            g = 0.0

            for n in range(nlength):

                m = np.random.randint(0, 4)
                if m == 0:
                    i -= 1
                elif m == 1:
                    i += 1
                elif m == 2:
                    j -= 1
                else:
                    j += 1

                if i == nx + 1:
                    i = nx - 1

                if B[i, j] == 1:
                    dV = Vmc[i, j] + g
                    sumV1 += dV
                    sumV2 += dV**2
                    kchains += 1
                    break

                g += rho[i, j]*dx**2/(4*eps)


        if kchains > 0:

            V1 = sumV1 / kchains
            V2 = sumV2 / kchains

            Vmc[i0, j0] = V1
            sigma_V[i0, j0] = np.sqrt((V2 - V1**2) / kchains)
            S[i0, j0] = kchains / Nchains

        if BLOCK:
            B[i0, j0] = 1


V_diff = np.abs(Vmc - Vrel)


fig, ax = plt.subplots(2, 2, figsize=(14, 10))

im0 = ax[0, 0].imshow(Vmc.T, origin='lower', cmap='plasma')
ax[0, 0].set_title("Vmc")
plt.colorbar(im0, ax=ax[0, 0])

im1 = ax[0, 1].imshow(V_diff.T, origin='lower', cmap='plasma')
ax[0, 1].set_title("|Vmc - Vrel|")
plt.colorbar(im1, ax=ax[0, 1])

im2 = ax[1, 0].imshow(sigma_V.T, origin='lower', cmap='plasma')
ax[1, 0].set_title("sigma_V")
plt.colorbar(im2, ax=ax[1, 0])

im3 = ax[1, 1].imshow(S.T, origin='lower', cmap='plasma')
ax[1, 1].set_title("absorbed chains")
plt.colorbar(im3, ax=ax[1, 1])

plt.tight_layout()
plt.show()