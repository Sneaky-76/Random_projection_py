###regular imports
import numpy as np

###specific imports (sklearn mostly, used only in __main__, not in code implementation)
from sklearn import random_projection
from sklearn.datasets import load_iris, fetch_openml
from sklearn.random_projection import johnson_lindenstrauss_min_dim

###iris dataset setup
iris = load_iris()
#y = iris.target     #target labels (0, 1, 2) are stored separately (5th column, 3 species in total)
iris_sample = iris.data       #get a 2D array from iris (150 rows x 4 columns)

###mnist dataset setup
mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="liac-arff")
mnist_dataset = (mnist.data.astype(np.float64)) / 255.0     #normalization [0,1] (pixels in 0-255 range)
mnist_sample = mnist_dataset[:784]      #getting the first n rows (to not get all 70k rows, rather 784x784)

def gen_gauss_matrix(original_dim, target_dim, random_state=None):
    #gaussiann distribution's spread equation (for gaussian random projection)
    scale = 1.0 / np.sqrt(target_dim)

    #using numpy's randomstate to match scikit-learn's exact sequence
    rng = np.random.RandomState(random_state)

    #sklearn generates a matrix of shape (target_dim, original_dim)
    #sample it using rng.normal and convert it to a python list
    #loc - center of the distrib, scale - deviation of distrib, size - output shape (t_dim*o_dim)
    raw_weights = rng.normal(loc=0.0, scale=scale, size=(target_dim, original_dim))

    #transposition, so shape is (original_dim, target_dim) to fit python matmul dimention (X fits W)
    #X = (n_samples, o_dim) [e.g. (150,4) with iris], R = (o_dim, t_dim) [e.g. (4, n)] and n = t_dim
    matrix = raw_weights.T.tolist()
    #m2 = np.transpose(raw_weights).tolist()
    #print(m2)
    return matrix

def matr_mult(X, R):                #X - the original (n_samples, o_dim), as (150,4); R - (o_dim, t_dim)
    n_samples = len(X)              #get the number of rows (data points, 150 for iris)
    original_dim = len(X[0])        #columns of X (o_dim)
    target_dim = len(R[0])          #columns of R (t_dim)

    #creating a 2D array for results, for now filled with 0.0 (since X*R: col = t_dim, row = n_samples)
    #for every row element, fill it with 0.0, with the amount of columns there is. n_samples runs once
    #per row, while t_dim does once per column
    result = [[0.0 for _ in range(target_dim)] for _ in range(n_samples)]

    for i in range(n_samples):
        for j in range(target_dim):
            total = 0.0                     #to reset every 2D array cell (previous one got 'result' assigned)
            for k in range(original_dim):
                total += X[i][k] * R[k][j]  #prev. mentioned multiplication + accumulation for result
            result[i][j] = total            #assign the mult+acc value to a cell

    return result                           #return the modified array


def random_projection_funct(X, target_dim, random_state=None):
    #if the list is multidimensional, homogeneous array of fixed-size items
    if isinstance(X, np.ndarray):
        X = X.tolist()  #since its an 'np' object, we also group using np-specific methods

    #safeguard - if a 1D list is passed, wrap it into a 2D list
    if len(X) > 0 and not isinstance(X[0], (list, tuple)):  #if the 1st element is not a list or a tuple
        X = [X]         #wrap it like a 2D list

    original_dim = len(X[0])
    random_matrix = gen_gauss_matrix(original_dim, target_dim, random_state=random_state)   #generating R matrix
    x_projected = matr_mult(X, random_matrix)

    return x_projected          #return the result of multiplication (n_samples, o_dim) -> (n_samples, t_dim)

if __name__ == "__main__":      #issued on direct execution

    target_dim_iris = 1
    target_dim_mnist = 40
    rand_state = 42

    projected_data = random_projection_funct(iris_sample, target_dim=target_dim_iris, random_state=rand_state)
    print("\n--- Projected Data (Iris)---")
    for row in projected_data[:10]:
            print([round(v, 5) for v in row])

    sklearn_result_I = random_projection.GaussianRandomProjection(n_components=target_dim_iris,
                                                                  random_state=rand_state).fit_transform(iris_sample)
    print("\n--- Scikit-Learn Result (Iris)---")
    print(np.round(sklearn_result_I[:10], 5))   #same rounding and number of rows as 'projected data'

    projected_data = random_projection_funct(mnist_sample, target_dim=target_dim_mnist, random_state=rand_state)

    print("\n--- Projected Data (MNIST)---")
    for row in projected_data[:10]:
        print([round(v, 5) for v in row])

    print("\n--- Scikit-Learn Result (MNIST)---")
    sklearn_result_M = random_projection.GaussianRandomProjection(n_components=target_dim_mnist,
                                                                  random_state=rand_state).fit_transform(mnist_sample)
    print(np.round(sklearn_result_M[:10], 5))
    print('\n')

    print("#---Timing comparison ---#\n")
    import timeit

    t1 = timeit.timeit("random_projection_funct(iris_sample, target_dim=target_dim_iris, random_state=rand_state)",
                        globals=globals(), number=10000)
    print(f"Manual implementation (Iris): {t1} [s]")

    t2 = timeit.timeit("random_projection.GaussianRandomProjection(n_components=target_dim_iris, random_state=rand_state).fit_transform(iris_sample)",
                        globals=globals(), number=10000)
    print(f"Scikit library (Iris): {t2} [s]")

    print(f"Time difference: {t1 - t2} [s]")      #by how much [s] does coded version lag behind the library
    print("\n-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-\n")

    t3 = timeit.timeit("random_projection_funct(mnist_sample, target_dim=target_dim_mnist, random_state=rand_state)",
                        globals=globals(), number=10)
    print(f"Manual implementation (MNIST): {t3} [s]")

    t4 = timeit.timeit("random_projection.GaussianRandomProjection(n_components=target_dim_mnist, random_state=rand_state).fit_transform(mnist_sample)",
                        globals=globals(), number=10)
    print(f"Scikit library (MNIST): {t4} [s]")

    print(f"Time difference: {t3 - t4} [s]")
