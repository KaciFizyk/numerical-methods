import numpy as np
import matplotlib.pyplot as plt

M = 10

def g1(x):
    return 1 + np.tanh(x)
a1 = -3
b1 = 3

def g2(x):
    return 1 / (1 + x**2)
a2 = 0
b2 = 10

def g3(x):
    return np.cos(np.pi * x)**10
a3 = 0
b3 = 1


n_values = [10**2, 10**3, 10**4, 10**5]

def podstawowa(n, g, a, b):
    x = np.random.uniform(a, b, n)
    y = (b - a) * g(x)

    g_mean = np.mean(y)
    g_mean2 = np.mean(y**2)
    g_var = (g_mean2 - g_mean**2) / n
    g_sigma = np.sqrt(g_var)
    error = g_sigma / g_mean * 100

    counts, bins = np.histogram(x, bins=M, range=(a, b))

    return g_mean, g_sigma, error, counts, bins


def systematyczna(n, g, a, b):
    dx = (b - a) / M
    pm = 1 / M
    
    total_mean = 0
    total_var = 0
    counts_sys = np.zeros(M)

    for m in range(M):
        xm = a + m * dx
        xm1 = xm + dx

        Nm = int(pm * n)

        x = np.random.uniform(xm, xm1, Nm)
        y = (b - a) * g(x)

        g_mean = np.mean(y)
        g_mean2 = np.mean(y**2)
        var_m = g_mean2 - g_mean**2

        total_mean += pm * g_mean
        total_var += (pm**2 / Nm) * var_m
        counts_sys[m] = Nm

    sigma = np.sqrt(total_var)
    error = sigma / total_mean * 100

    return total_mean, sigma, error, counts_sys


def sigma100(g, a, b):
    dx = (b - a) / M
    sigmas = []

    for m in range(M):
        xm = a + m * dx
        xm1 = xm + dx
        x = np.random.uniform(xm, xm1, 100)
        y = (b - a) * g(x)
        sigma = np.std(y)
        sigmas.append(sigma)

    return np.array(sigmas)


def warstwowa(n, g, a, b):
    dx = (b - a) / M
    pm = 1 / M

    sigma_prog = sigma100(g, a, b)
    weights = pm * sigma_prog
    weights = weights / np.sum(weights)

    total_mean = 0
    total_var = 0
    counts_war = np.zeros(M)

    for m in range(M):
        xm = a + m * dx
        xm1 = xm + dx

        Nm = int(weights[m]*n)
        if Nm ==0:
            Nm = 1

        x = np.random.uniform(xm, xm1, Nm)
        y = (b - a) * g(x)

        g_mean = np.mean(y)
        g_mean2 = np.mean(y**2)
        var_m = g_mean2 - g_mean**2

        total_mean += pm * g_mean
        total_var += (pm**2 / Nm) * var_m
        counts_war[m] = Nm

    sigma = np.sqrt(total_var)
    error = sigma / total_mean * 100

    return total_mean, sigma, error, counts_war




results = []

for n in n_values:
    # podstawowa
    g1_mean, g1_sigma, g1_error, g1_counts, g1_bins = podstawowa(n, g1, a1, b1)
    g2_mean, g2_sigma, g2_error, g2_counts, g2_bins = podstawowa(n, g2, a2, b2)
    g3_mean, g3_sigma, g3_error, g3_counts, g3_bins = podstawowa(n, g3, a3, b3)

    # systematyczna
    g1_sys_mean, g1_sys_sigma, g1_sys_error, g1_sys_counts = systematyczna(n, g1, a1, b1)
    g2_sys_mean, g2_sys_sigma, g2_sys_error, g2_sys_counts = systematyczna(n, g2, a2, b2)
    g3_sys_mean, g3_sys_sigma, g3_sys_error, g3_sys_counts = systematyczna(n, g3, a3, b3)

    # warstwowa
    g1_war_mean, g1_war_sigma, g1_war_error, g1_war_counts = warstwowa(n, g1, a1, b1)
    g2_war_mean, g2_war_sigma, g2_war_error, g2_war_counts = warstwowa(n, g2, a2, b2)
    g3_war_mean, g3_war_sigma, g3_war_error, g3_war_counts = warstwowa(n, g3, a3, b3)


    results.append({
        "N": n,
        "funkcja": "C1",
        
        "podstawowa_mean": g1_mean,
        "podstawowa_sigma": g1_sigma,
        "podstawowa_error": g1_error,
        
        "systematyczna_mean": g1_sys_mean,
        "systematyczna_sigma": g1_sys_sigma,
        "systematyczna_error": g1_sys_error,
        
        "warstwowa_mean": g1_war_mean,
        "warstwowa_sigma": g1_war_sigma,
        "warstwowa_error": g1_war_error,
    })

    results.append({
        "N": n,
        "funkcja": "C2",
        
        "podstawowa_mean": g2_mean,
        "podstawowa_sigma": g2_sigma,
        "podstawowa_error": g2_error,
        
        "systematyczna_mean": g2_sys_mean,
        "systematyczna_sigma": g2_sys_sigma,
        "systematyczna_error": g2_sys_error,
        
        "warstwowa_mean": g2_war_mean,
        "warstwowa_sigma": g2_war_sigma,
        "warstwowa_error": g2_war_error,
    })

    results.append({
        "N": n,
        "funkcja": "C3",
        
        "podstawowa_mean": g3_mean,
        "podstawowa_sigma": g3_sigma,
        "podstawowa_error": g3_error,
        
        "systematyczna_mean": g3_sys_mean,
        "systematyczna_sigma": g3_sys_sigma,
        "systematyczna_error": g3_sys_error,
        
        "warstwowa_mean": g3_war_mean,
        "warstwowa_sigma": g3_war_sigma,
        "warstwowa_error": g3_war_error,
    })


print(results)
    
plt.bar(range(M), g1_counts)
plt.title(f"C1 podstawowa, N={n}")
plt.xlabel("Podprzedział")
plt.ylabel("Liczba punktów")
plt.show()

plt.bar(range(M), g1_sys_counts)
plt.title(f"C2 systematyczna, N={n}")
plt.xlabel("Podprzedział")
plt.ylabel("Liczba punktów")
plt.show()

plt.bar(range(M), g1_war_counts)
plt.title(f"C3 warstwowa, N={n}")
plt.xlabel("Podprzedział")
plt.ylabel("Liczba punktów")
plt.show()

print(M)
print(g1_counts)
print(g1_sys_counts)
print(g1_war_counts)

