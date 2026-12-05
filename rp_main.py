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

if __name__ == "__main__":
    main()