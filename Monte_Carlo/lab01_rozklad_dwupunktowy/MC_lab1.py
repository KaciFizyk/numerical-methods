import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))  # ścieżki względem folderu skryptu
import numpy as np
import matplotlib.pyplot as plt

p_values = [0.1, 0.5, 0.9]
N = int(1e7)

plt.figure(1)
plt.figure(2)

with open("wyniki.txt", "w") as f:

    f.write("n\tp\tX_mean\tvar_num\tmean_teo\tvar_teo\terr_mean\terr_var\n")

    for p in p_values:
        sum_X = 0
        sum_X2 = 0

        results = []

        n_points = [10**k for k in range(2, 8)]
        current_n_index = 0

        for i in range(1, N + 1):
            U = np.random.uniform(0, 1)
            if U < p:
                X = 1
            else:
                X = 0

            sum_X += X
            sum_X2 += X

            if current_n_index < len(n_points) and i == n_points[current_n_index]:

                X_mean = sum_X / i
                X2_mean = sum_X2 / i
                var_num = (X2_mean - X_mean**2 ) / i
                var_teo = (p - p**2) / i

                err_mean = np.fabs((X_mean - p) / p)
                err_var = np.fabs((var_num - var_teo) / var_teo)

                results.append([i, err_mean, err_var])

                f.write(f"{i}\t{p}\t{X_mean:.6e}\t{var_num:.6e}\t"
                        f"{p:.6e}\t{var_teo:.6e}\t"
                        f"{err_mean:.6e}\t{err_var:.6e}\n")

                current_n_index += 1

        n_vals = [row[0] for row in results]
        err_mean_vals = [row[1] for row in results]
        err_var_vals = [row[2] for row in results]

        #błąd średniej
        plt.figure(1)
        plt.loglog(n_vals, err_mean_vals, marker='o', label=f"p={p}")

        #błąd wariancji
        plt.figure(2)
        plt.loglog(n_vals, err_var_vals, marker='o', label=f"p={p}")


plt.figure(1)
plt.xlabel("n")
plt.ylabel("Błąd względny średniej <Z>")
plt.grid(True)
plt.legend()

plt.figure(2)
plt.xlabel("n")
plt.ylabel("Błąd względny wariancji var")
plt.grid(True)
plt.legend()

plt.show()