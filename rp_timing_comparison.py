import rp_main

c = "rp_main."  #stands for "command". easy to fix if done that way (as the prefix is necessary in this scenario)

print("#---------------------- Timing comparison ----------------------#\n")
import timeit

##########
t1 = timeit.timeit(f"{c}iris_calc.random_projection_funct({c}iris_sample, target_dim={c}target_dim_iris, "
                   f"random_state={c}rand_state)", globals=globals(), number=10000)
print(f"Manual implementation (Iris): {t1} [s]")

##########
t2 = timeit.timeit(f"{c}random_projection.GaussianRandomProjection(n_components={c}target_dim_iris, "
    f"random_state={c}rand_state).fit_transform({c}iris_sample)", globals=globals(), number=10000)
print(f"Scikit library (Iris): {t2} [s]")

print(f"Time difference: {t1 - t2} [s]")  #by how much [s] does coded version lag behind the library
print("\n-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-\n")
##########
t3 = timeit.timeit(f"{c}mnist_calc.random_projection_funct({c}mnist_sample, target_dim={c}target_dim_mnist,"
                   f" random_state={c}rand_state)", globals=globals(), number=10)
print(f"Manual implementation (MNIST): {t3} [s]")

##########
t4 = timeit.timeit(f"{c}random_projection.GaussianRandomProjection(n_components={c}target_dim_mnist, "
                   f"random_state={c}rand_state).fit_transform({c}mnist_sample)", globals=globals(), number=10)
print(f"Scikit library (MNIST): {t4} [s]")

print(f"Time difference: {t3 - t4} [s]")

import matplotlib.pyplot as plt

labels = ["Iris (10000 runs)", "MNIST (10 runs)"]
manual_times = [t1, t3]
sklearn_times = [t2, t4]
x_pos = rp_main.np.arange(len(labels))
bar_width = 0.35

fig, ax = plt.subplots(figsize=(8, 5))
bars_manual = ax.bar(x_pos - bar_width / 2, manual_times, bar_width, label="Manual")
bars_sklearn = ax.bar(x_pos + bar_width / 2, sklearn_times, bar_width, label="Scikit-learn")

ax.set_xticks(x_pos)
ax.set_xticklabels(labels)
ax.set_ylabel("Execution Time [s]")
ax.set_title("Random Projection Execution Time Comparison")
ax.legend()
ax.grid(True, axis="y", alpha=0.3)

for bar in list(bars_manual) + list(bars_sklearn):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2, height, f"{height:.3f}s", ha="center", va="bottom", fontsize=9)

plt.tight_layout()
plt.show()