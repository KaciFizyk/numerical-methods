import numpy as np
import matplotlib.pyplot as plt

n = 10000

# sferycznie konturowany - normalny
U1 = np.random.rand(n)
U2 = np.random.rand(n)

X = np.sqrt(-2*np.log(1-U1)) * np.cos(2*np.pi*U2)
Y = np.sqrt(-2*np.log(1-U1)) * np.sin(2*np.pi*U2)

plt.scatter(X, Y, color="black", s=1)
plt.axis('equal')
plt.show()


# normalizacja do koła
X_p = X / np.sqrt(X**2+Y**2)
Y_p = Y / np.sqrt(X**2+Y**2)
R = np.sqrt(U1)

X_c = R * X_p
Y_c = R * Y_p

plt.scatter(X_c, Y_c, color="red", s=1)
plt.axis('equal')
plt.show()


# transformacja do elipsy
alpha = np.pi/4
b1 = 1
b2 = 0.2

R_alpha = np.array([
    [np.cos(alpha), -np.sin(alpha)],
    [np.sin(alpha),  np.cos(alpha)]
])

e_x = np.array([1, 0])
e_y = np.array([0, 1])
r1 = b1 * (R_alpha @ e_x)
r2 = b2 * (R_alpha @ e_y)
A = np.column_stack((r1, r2))

points_c = np.vstack((X_c, Y_c))
points_el = A @ points_c
X_el, Y_el = points_el

plt.scatter(X_el, Y_el, color="blue", s=1)
plt.axis('equal')
plt.show()



# kowariancje
def covariance(X,Y):
    mean_x = np.mean(X)
    mean_y = np.mean(Y)
    mean_x2 = np.mean(X**2)
    mean_y2 = np.mean(Y**2)
    mean_xy = np.mean(X * Y)

    var_x = mean_x2 - mean_x**2
    var_y = mean_y2 - mean_y**2

    cov_xy = mean_xy - mean_x * mean_y
    cov_matrix = np.array([[var_x, cov_xy], [cov_xy, var_y]])
    r_xy = cov_xy / np.sqrt(var_x * var_y)
    return r_xy, cov_matrix

r_xy_el, cov_matrix_el = covariance(X_el, Y_el)
print("Współczynnik korelacji r_xy =", r_xy_el)
print("Macierz kowariancji: \n", cov_matrix_el)

# transformacja do elipsy dla rozkładu normalnego
points_gauss = np.vstack((X, Y))
points_el_gauss = A @ points_gauss
X_g, Y_g = points_el_gauss

plt.scatter(X_g, Y_g, color="green", s=1)
plt.axis('equal')
plt.show()

r_xy_el_g, cov_matrix_el_g = covariance(X_g, Y_g)
print("Współczynnik korelacji r_xy (gauss) =", r_xy_el_g)
print("Macierz kowariancji: \n", cov_matrix_el_g)
