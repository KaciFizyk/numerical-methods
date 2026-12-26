import numpy as np
import matplotlib.pyplot as plt

n = 10000

U1 = np.random.rand(n)
U2 = np.random.rand(n)
U3 = np.random.rand(n)

X = np.sqrt(-2*np.log(1-U1)) * np.cos(2*np.pi*U2)
Y = np.sqrt(-2*np.log(1-U1)) * np.sin(2*np.pi*U2)
X_p = X / np.sqrt(X**2+Y**2)
Y_p = Y / np.sqrt(X**2+Y**2)
q = np.sqrt(U3)
X_c = q * X_p
Y_c = q * Y_p

plt.scatter(X_c, Y_c, color="black", s=1)
plt.axis('equal')
plt.show()


def calc_theta(x, y, cx, cy, r):
    return (x-cx)**2 + (y-cy)**2 <= r**2

def calc_S(theta, n, r):
    S = np.pi * r**2 * np.sum(theta) / n
    return S

def calc_error(theta, n, r):
    mu1 = np.mean(np.pi * r**2 * theta)
    mu2 = mu1 * np.pi * r**2
    sigma = np.sqrt(np.maximum(0, mu2 - mu1**2) / n)
    return sigma


RA = 1
RB = np.sqrt(2)*RA
# rA
xA = RA + RB
yA = 0
# rB
xB = 0
yB = 0

X_A = RA * X_c + xA
Y_A = RA * Y_c + yA
X_B = RB * X_c + xB
Y_B = RB * Y_c + yB

# punkty które są w kole B, ale są wygenerowane w A
inside_B = calc_theta(X_A, Y_A, xB, yB, RB)
# całka to ich suma
theta = inside_B.astype(float)

print("Pole wspólne:", calc_S(theta, n, RA))
print("Błąd:", calc_error(theta, n, RA))

plt.scatter(X_B, Y_B, s=1, color="red")
plt.scatter(X_A, Y_A, c=inside_B, s=1)
plt.gca().set_aspect('equal', adjustable='box')
plt.show()



n_values = [10**2, 10**3, 10**4, 10**5, 10**6]
S_A = []
S_B = []
sigma_A = []
sigma_B = []

# rA
xA = RB + 0.5*RA
# xA = 0
yA = 0
# rB
xB = 0
yB = 0

for n in n_values:
    U1 = np.random.rand(n)
    U2 = np.random.rand(n)
    U3 = np.random.rand(n)

    X = np.sqrt(-2*np.log(U1)) * np.cos(2*np.pi*U2)
    Y = np.sqrt(-2*np.log(U1)) * np.sin(2*np.pi*U2)
    X_p = X / np.sqrt(X**2 + Y**2)
    Y_p = Y / np.sqrt(X**2 + Y**2)
    q = np.sqrt(U3)
    X_c = q * X_p
    Y_c = q * Y_p

    X_A = RA * X_c + xA
    Y_A = RA * Y_c + yA
    X_B = RB * X_c + xB
    Y_B = RB * Y_c + yB

    inside_B = calc_theta(X_A, Y_A, xB, yB, RB)
    theta = inside_B.astype(float)
    S = calc_S(theta, n, RA)
    sigma = calc_error(theta, n, RA)
    S_A.append(S)
    sigma_A.append(sigma)

    if n == 10**4:
        plt.scatter(X_B, Y_B, s=1, color="red")
        plt.scatter(X_A, Y_A, c=inside_B, s=1)
        plt.gca().set_aspect('equal', adjustable='box')
        plt.show()
    


for n in n_values:
    U1 = np.random.rand(n)
    U2 = np.random.rand(n)
    U3 = np.random.rand(n)

    X = np.sqrt(-2*np.log(U1)) * np.cos(2*np.pi*U2)
    Y = np.sqrt(-2*np.log(U1)) * np.sin(2*np.pi*U2)
    X_p = X / np.sqrt(X**2 + Y**2)
    Y_p = Y / np.sqrt(X**2 + Y**2)
    q = np.sqrt(U3)
    X_c = q * X_p
    Y_c = q * Y_p

    X_B = RB * X_c + xB
    Y_B = RB * Y_c + yB
    X_A = RA * X_c + xA
    Y_A = RA * Y_c + yA

    inside_A = calc_theta(X_B, Y_B, xA, yA, RA)
    theta = inside_A.astype(float)
    S = calc_S(theta, n, RB)
    sigma = calc_error(theta, n, RB)
    S_B.append(S)
    sigma_B.append(sigma)

    if n == 10**4:
        plt.scatter(X_A, Y_A, s=1, color="red")
        plt.scatter(X_B, Y_B, c=inside_A, s=1)
        plt.gca().set_aspect('equal', adjustable='box')
        plt.show()


plt.errorbar(n_values, S_A, yerr=sigma_A, fmt='o-', label='alpha = A')
plt.errorbar(n_values, S_B, yerr=sigma_B, fmt='s-', label='alpha = B')
plt.xscale("log")
plt.xlabel("n")
plt.ylabel("Pole wspólne")
plt.legend()
plt.show()


print("Pola wspólne dla alfa = A: ", S_A)
print("Błędy gdy alfa = A: ", sigma_A)
print("Pola wspólne dla alfa = B: ", S_B)
print("Błędy gdy alfa = B: ", sigma_B)

