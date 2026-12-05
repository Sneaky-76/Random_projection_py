import numpy as np

###iris dataset setup
# iris = load_iris()
# iris_sample = iris.data       #get a 2D array from iris (150 rows x 4 columns)
#
# ###mnist dataset setup
# mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="liac-arff")
# mnist_dataset = (mnist.data.astype(np.float64)) / 255.0
# mnist_sample = mnist_dataset[:784]  #getting the first n rows (to not get all 70k rows, rather 784x784)

################# Actual script implementation #################

class RandomProjection:
    def __init__(self, dataset, target_dim, rand_state):
        self.dataset = dataset
        self.target_dim = target_dim
        self.rand_state = rand_state
    def gen_gauss_matrix(self, original_dim, target_dim, random_state=None):
        scale = 1.0 / np.sqrt(target_dim)
        rng = np.random.RandomState(random_state)

        raw_weights = rng.normal(loc=0.0, scale=scale, size=(target_dim, original_dim))
        matrix = raw_weights.T.tolist()

        return matrix

    def matr_mult(self, X, R):
        n_samples = len(X)              #get the number of rows (data points, 150 for iris)
        original_dim = len(X[0])        #columns of X (o_dim)
        target_dim = len(R[0])          #columns of R (t_dim)

        result = [[0.0 for _ in range(target_dim)] for _ in range(n_samples)]   #2D array for results

        for i in range(n_samples):
            for j in range(target_dim):
                total = 0.0                     #to reset every 2D array cell (previous one got 'result' assigned)
                for k in range(original_dim):
                    total += X[i][k] * R[k][j]  #multiplication + accumulation for result
                result[i][j] = total

        return result

    def random_projection_funct(self, X, target_dim, random_state=None):
        if isinstance(X, np.ndarray):
            X = X.tolist()  #since its an np object, we also group using np-specific methods

        if len(X) > 0 and not isinstance(X[0], (list, tuple)):
            X = [X]         #wrap it like a 2D list if not done already

        original_dim = len(X[0])
        random_matrix = self.gen_gauss_matrix(original_dim, target_dim, random_state=random_state)
        x_projected = self.matr_mult(X, random_matrix)

        return x_projected  #return the result of multiplication (n_samples, o_dim) -> (n_samples, t_dim)