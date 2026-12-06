################# Preparing libraries & data #################

from random_projection import RandomProjection, np
from sklearn import random_projection
from sklearn.datasets import load_iris, fetch_openml
from sklearn.random_projection import johnson_lindenstrauss_min_dim

###iris dataset setup
iris = load_iris()
iris_sample = iris.data     #get a 2D array from iris (150 rows x 4 columns)
iris_targ = iris.target

###mnist dataset setup
mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="liac-arff")
mnist_dataset = (mnist.data.astype(np.float64)) / 255.0
mnist_sample = mnist_dataset[:784]  #getting the first n rows (to not get all 70k rows, rather 784x784)
mnist_targ = mnist.target.astype(int)

target_dim_iris = 1
target_dim_mnist = 20
rand_state = 42

iris_calc = RandomProjection(iris_sample, target_dim_iris, rand_state)
mnist_calc = RandomProjection(mnist_sample, target_dim_mnist, rand_state)

############## Main for visual data comparison ###############

def main():

    ###section dedicated to checking dimension using build-in methods (lindenstrauss lemma)
    # eps = 0.1    #experimental values [can be in range (0.01; 0.99)]
    # min_dim_iris = johnson_lindenstrauss_min_dim(n_samples=len(iris_sample), eps=eps)   #num of rows, for col: len(arr[0])
    # min_dim_mnist = johnson_lindenstrauss_min_dim(n_samples=len(mnist_sample), eps=eps)
    # print(min_dim_iris)
    # print(min_dim_mnist)

    print("\n#---------------------- Projected data (Iris)----------------------#\n")
    projected_data_iris = iris_calc.random_projection_funct(iris_sample, target_dim=target_dim_iris,
                                             random_state=rand_state)  # might also be random_array
    # instead of X (iris_data)
    print(f"The target dimention is: {target_dim_iris}")
    for row in projected_data_iris[:10]:        #10 rows for showcase only (the other dim than reduced one [cols])
        print([round(v, 5) for v in row])       #round to the 3rd decimal place
    print('\n')

    print("#---------------------- Scikit data (Iris)----------------------#\n")
    #'I' stands for Iris dataset usage
    print(f"The target dimention is: {target_dim_iris}")
    sklearn_result_I = random_projection.GaussianRandomProjection(n_components=target_dim_iris,
                                                                  random_state=rand_state).fit_transform(iris_sample)

    print(np.round(sklearn_result_I[:10], 5))  #same rounding and number of rows as 'projected data'
    print('\n')

    print("#---------------------- Projected data (MNIST)----------------------#\n")
    projected_data_mnist = mnist_calc.random_projection_funct(mnist_sample, target_dim=target_dim_mnist, random_state=rand_state)

    print(f"The target dimention is: {target_dim_mnist}")
    for row in projected_data_mnist[:10]:
        print([round(v, 5) for v in row])
    print('\n')

    print("#---------------------- Scikit data (MNIST)----------------------#\n")
    #'M' stands for MNIST dataset usage
    print(f"The target dimention is: {target_dim_mnist}")
    sklearn_result_M = random_projection.GaussianRandomProjection(n_components=target_dim_mnist,
                                                                  random_state=rand_state).fit_transform(mnist_sample)

    print(np.round(sklearn_result_M[:10], 5))
    print('\n')

    import matplotlib.pyplot as plt

    proj_iris_arr = np.asarray(projected_data_iris)
    proj_mnist_arr = np.asarray(projected_data_mnist)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    for cls_idx, cls_name in enumerate(iris.target_names):
        mask = iris_targ == cls_idx
        axes[0, 0].scatter(proj_iris_arr[mask, 0], np.full(np.sum(mask), cls_idx), alpha=0.7, label=cls_name)
    axes[0, 0].set_yticks(range(len(iris.target_names)))
    axes[0, 0].set_yticklabels(iris.target_names)
    axes[0, 0].set_xlabel("Projected Component 1")
    axes[0, 0].set_title(f"Iris 1D Random Projection (target_dim={target_dim_iris})")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    scatter_mnist = axes[0, 1].scatter(
        proj_mnist_arr[:, 0],
        proj_mnist_arr[:, 1],
        c=mnist_targ[:len(proj_mnist_arr)],
        cmap="tab10",
        s=12,
        alpha=0.75,
    )
    fig.colorbar(scatter_mnist, ax=axes[0, 1], ticks=range(10), label="Digit Class")
    axes[0, 1].set_xlabel("Projected Component 1")
    axes[0, 1].set_ylabel("Projected Component 2")
    axes[0, 1].set_title("MNIST First 2 Projected Components")
    axes[0, 1].grid(True, alpha=0.3)

    idx_i, idx_j = np.triu_indices(100, k=1)
    dist_orig = np.linalg.norm(mnist_sample[idx_i] - mnist_sample[idx_j], axis=1)
    dist_proj = np.linalg.norm(proj_mnist_arr[idx_i] - proj_mnist_arr[idx_j], axis=1)
    max_dist = max(dist_orig.max(), dist_proj.max())
    axes[1, 0].scatter(dist_orig, dist_proj, s=5, alpha=0.25)
    axes[1, 0].plot([0, max_dist], [0, max_dist], color="red", linestyle="--", label="y = x")
    axes[1, 0].set_xlabel("Original Pairwise Distance (784D)")
    axes[1, 0].set_ylabel(f"Projected Pairwise Distance ({target_dim_mnist}D)")
    axes[1, 0].set_title("MNIST Pairwise Distance Preservation (First 100 Samples)")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    manual_flat = proj_mnist_arr.ravel()
    sklearn_flat = sklearn_result_M.ravel()
    max_err = np.max(np.abs(manual_flat - sklearn_flat))
    min_val = min(manual_flat.min(), sklearn_flat.min())
    max_val = max(manual_flat.max(), sklearn_flat.max())
    axes[1, 1].scatter(sklearn_flat, manual_flat, s=5, alpha=0.3)
    axes[1, 1].plot([min_val, max_val], [min_val, max_val], color="red", linestyle="--", label="y = x")
    axes[1, 1].set_xlabel("Scikit-learn Output")
    axes[1, 1].set_ylabel("Manual Implementation Output")
    axes[1, 1].set_title(f"MNIST Numerical Agreement (max |diff| = {max_err:.2e})")
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()