import numpy as np
import matplotlib.pyplot as plt


k1 = 1.0
k2 = 1.0
k3 = 0.001
k4 = 0.01
x1_0 = 120
x2_0 = 80
x3_0 = 1
tmax = 200
N = 50
dt_hist = tmax / N

Pmax = 100

h1 = np.zeros(N)
h2 = np.zeros(N)

for p in range(Pmax):

    t = 0.0
    x1 = x1_0
    x2 = x2_0
    x3 = x3_0

    # histogram dla pojedynczej ścieżki
    h0 = np.zeros(N)
    ncount = np.zeros(N)

    t_list = [t]
    x1_list = [x1]
    x2_list = [x2]
    x3_list = [x3]

    while t < tmax:

        G1 = k1
        G2 = k2
        G3 = k3 * x1 * x2
        G4 = k4 * x3

        Gmax = G1 + G2 + G3 + G4

        U1 = np.random.rand()
        U2 = np.random.rand()
        dt = -np.log(U1) / Gmax

        if U2 <= G1 / Gmax:
            m = 1
        elif U2 <= (G1 + G2) / Gmax:
            m = 2
        elif U2 <= (G1 + G2 + G3) / Gmax:
            m = 3
        else:
            m = 4

        if m == 1:
            x1 += 1
        elif m == 2:
            x2 += 1
        elif m == 3:
            x1 -= 1
            x2 -= 1
            x3 += 1
        elif m == 4:
            x3 -= 1

        t += dt

        t_list.append(t)
        x1_list.append(x1)
        x2_list.append(x2)
        x3_list.append(x3)

        # pojedyncza ścieżka
        if t < tmax:
            l = int(t / dt_hist)
            if l < N:
                h0[l] += x3
                ncount[l] += 1

    # uśrednianie po wielu
    for l in range(N):
        if ncount[l] > 0:
            x3_t = h0[l] / ncount[l]
            h1[l] += x3_t
            h2[l] += x3_t**2


    if Pmax == 1:
        plt.plot(t_list, x1_list, label='x1')
        plt.plot(t_list, x2_list, label='x2')
        plt.plot(t_list, x3_list, label='x3')

    if Pmax == 5:
        plt.plot(t_list, x1_list, alpha=0.6, linestyle='-', color='magenta')
        plt.plot(t_list, x2_list, alpha=0.6, linestyle='-', color='cyan')
        plt.plot(t_list, x3_list, alpha=0.6, linestyle='-', color='lime')



x3_mean = np.zeros(N)
x3_mean2 = np.zeros(N)
sigma = np.zeros(N)
time_axis = np.zeros(N)

for l in range(N):
    x3_mean[l] = h1[l] / Pmax
    x3_mean2[l] = h2[l] / Pmax
    sigma[l] = np.sqrt((x3_mean2[l] - x3_mean[l]**2) / Pmax)
    time_axis[l] = (l + 0.5) * dt_hist

# wykresy końcowe
if Pmax == 1:
    plt.legend()
    plt.ylabel("zliczenia")
    plt.xlabel("t")
    plt.grid(True)
    plt.show()

elif Pmax == 5:
    plt.ylabel("zliczenia")
    plt.xlabel("t")
    plt.grid(True)
    plt.plot([], [], color='magenta', label='x1')
    plt.plot([], [], color='cyan', label='x2')
    plt.plot([], [], color='lime', label='x3')
    plt.legend()
    plt.show()

elif Pmax == 100:
    plt.errorbar(time_axis, x3_mean, yerr=sigma, fmt='o', markersize=3, capsize=3)
    plt.xlabel("t")
    plt.ylabel("x3")
    plt.grid(True)
    plt.show()