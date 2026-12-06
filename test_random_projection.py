import numpy as np
from sklearn.random_projection import GaussianRandomProjection
from random_projection import RandomProjection


def test_init():
    rp = RandomProjection(dataset=[[1, 2]], target_dim=1, rand_state=42)
    assert rp.dataset == [[1, 2]]
    assert rp.target_dim == 1
    assert rp.rand_state == 42


def test_gen_gauss_matrix_shape():
    rp = RandomProjection(dataset=None, target_dim=3, rand_state=0)
    matrix = rp.gen_gauss_matrix(original_dim=5, target_dim=3, random_state=0)

    assert isinstance(matrix, list)
    assert len(matrix) == 5
    assert len(matrix[0]) == 3


def test_gen_gauss_matrix_same_seed():
    rp = RandomProjection(dataset=None, target_dim=2, rand_state=42)
    m1 = rp.gen_gauss_matrix(original_dim=4, target_dim=2, random_state=42)
    m2 = rp.gen_gauss_matrix(original_dim=4, target_dim=2, random_state=42)

    assert m1 == m2


def test_matr_mult():
    rp = RandomProjection(dataset=None, target_dim=2, rand_state=0)
    X = [[1, 2], [3, 4]]
    R = [[1, 0], [0, 2]]

    result = rp.matr_mult(X, R)

    assert result == [[1.0, 4.0], [3.0, 8.0]]


def test_random_projection_1d_and_2d():
    rp = RandomProjection(dataset=None, target_dim=2, rand_state=42)

    res_2d = rp.random_projection_funct([[1, 2, 3], [4, 5, 6]], target_dim=2, random_state=42)
    res_1d = rp.random_projection_funct([1, 2, 3], target_dim=2, random_state=42)

    assert len(res_2d) == 2 and len(res_2d[0]) == 2
    assert len(res_1d) == 1 and len(res_1d[0]) == 2


def test_matches_sklearn():
    X = np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])
    rp = RandomProjection(dataset=X, target_dim=2, rand_state=42)

    my_result = rp.random_projection_funct(X, target_dim=2, random_state=42)
    sklearn_result = GaussianRandomProjection(n_components=2, random_state=42).fit_transform(X)

    assert np.allclose(my_result, sklearn_result)