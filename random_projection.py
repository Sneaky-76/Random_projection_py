import numpy as np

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
        arr_x = np.asarray(X, dtype=np.float64)     #32 = 2^7, while mnist pixels are 0-255, so 2^8 (float64)
        arr_r = np.asarray(R, dtype=np.float64)     #those contain both dims (shape and ndim [rows]) and strides, so A[i][j]
        result = np.atleast_2d(arr_x @ arr_r)

        return result.tolist()

    def random_projection_funct(self, X, target_dim, random_state=None):
        if isinstance(X, np.ndarray):
            X = X.tolist()      #since its an np object, we also group using np-specific methods

        if len(X) > 0 and not isinstance(X[0], (list, tuple)):
            X = [X]             #wrap it like a 2D list if not done already

        original_dim = len(X[0])
        random_matrix = self.gen_gauss_matrix(original_dim, target_dim, random_state=random_state)
        x_projected = self.matr_mult(X, random_matrix)

        return x_projected      #return the result of multiplication (n_samples, o_dim) -> (n_samples, t_dim)