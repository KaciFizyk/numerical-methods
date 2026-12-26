import numpy as np
import matplotlib.pyplot as plt

def f(x):
    return (4/5)*(1 + x - x**3)

def F(x):
    return (4/5)*(x + x**2/2 - x**4/4)

def chi2_test(data, edges, expected):

    observed, _ = np.histogram(data, bins=edges)
    chi2_stat = np.sum((observed - expected)**2 / expected)
    print("Statystyka chi2: ", chi2_stat)
    if chi2_stat > 16.92:
        print("Odrzucamy hipotezę zerową")
    else:
        print("Nie ma podstaw do odrzucenia hipotezy zerowej")

x_siatka = np.linspace(0,1,200)

g1 = 4/5
N = int(1e6)

# expected histogram:
edges = np.linspace(0,1,11)
centers = (edges[:-1] + edges[1:]) / 2
width = edges[1] - edges[0]
p = F(edges[1:]) - F(edges[:-1])
expected = N * p

# rozkład złożony
wynik1 = []

for i in range(N-1):
    U1 = np.random.uniform(0, 1)
    U2 = np.random.uniform(0, 1)

    if U1 <= g1:
        X = U2
    else:
        X = np.sqrt(1-np.sqrt(1-U2))

    wynik1.append(X)

plt.hist(wynik1, bins=10, density=True, label="observed", color="blue", alpha=0.5)
# plt.bar(centers, h, width=width, label="f(x)", color="red", alpha=0.5)
plt.plot(x_siatka, f(x_siatka),label="f(x)", color="red")
plt.xlabel("X")
plt.legend()
plt.ylim(0.8, 1.15)
plt.grid(True)
plt.show()

chi2_test(wynik1, edges, expected)


# markov dla delta = 0.5
delta = 0.5

wynik2 = np.zeros(N)

for i in range(N-1):
    U1 = np.random.uniform(0, 1)
    U2 = np.random.uniform(0, 1)

    x_new = wynik2[i] + (2*U1 - 1)*delta
    p_acc = min(f(x_new)/f(wynik2[i]), 1)

    if 0 <= x_new <= 1 and U2 <= p_acc:
        wynik2[i+1] = x_new
    else:
        wynik2[i+1] = wynik2[i]


plt.hist(wynik2, bins=10, density=True, label="observed", color="green", alpha=0.5)
plt.plot(x_siatka, f(x_siatka),label="f(x)", color="red")
plt.xlabel("X")
plt.legend()
plt.ylim(0.8, 1.15)
plt.grid(True)
plt.show()

chi2_test(wynik2, edges, expected)


# metoda odrzucania
wynik3 = []

while len(wynik3) < N:
    U1 = np.random.uniform(0, 1)
    G2 = 1.15 * np.random.uniform(0,1)

    if G2 <= f(U1):
        wynik3.append(U1)

plt.hist(wynik3, bins=10, density=True, label="observed", color="magenta", alpha=0.5)
plt.plot(x_siatka, f(x_siatka),label="f(x)", color="red")
plt.xlabel("X")
plt.legend()
plt.ylim(0.8, 1.15)
plt.grid(True)
plt.show()

chi2_test(wynik3, edges, expected)


# markov dla delta = 0.05
delta = 0.05

wynik4 = np.zeros(N)

for i in range(N-1):
    U1 = np.random.uniform(0, 1)
    U2 = np.random.uniform(0, 1)

    x_new = wynik4[i] + (2*U1 - 1)*delta
    p_acc = min(f(x_new)/f(wynik4[i]), 1)

    if 0 <= x_new <= 1 and U2 <= p_acc:
        wynik4[i+1] = x_new
    else:
        wynik4[i+1] = wynik4[i]


plt.hist(wynik4, bins=10, density=True, label="observed", color="lime", alpha=0.7)
plt.plot(x_siatka, f(x_siatka),label="f(x)", color="red")
plt.xlabel("X")
plt.legend()
plt.ylim(0.8, 1.15)
plt.grid(True)
plt.show()

chi2_test(wynik4, edges, expected)
