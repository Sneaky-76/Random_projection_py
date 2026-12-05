import rp_main

rp_main.main()  #needs to be ran again, cause of the __name__ boundary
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