import numpy as np
from scipy.stats import chi2




from knit.run_test import compute_and_aggregate_pvalue_for_test_stat
def test_compute_and_aggregate_pvalue_for_test_stat():
    test_stat_array = np.random.uniform(0, 30, size = (5,5))
    truncation_X = 10
    truncation_e = 2
    pval_agg, pval_array = compute_and_aggregate_pvalue_for_test_stat(test_stat_array, truncation_X, truncation_e)

    # Check that pval_agg is between 0 and 1
    assert pval_agg <= 1

    # Check pval_agg has been calculated correctly
    assert np.min((np.min(pval_array)*pval_array.shape[0]*pval_array.shape[1], 1)) == pval_agg

    # Check a single pval has been calculated correctly
    assert pval_array[2,3] == chi2.sf(test_stat_array[2,3], df = truncation_X*truncation_e)



from knit.run_test import compute_gram_matrix
def test_compute_gram_matrix():
    n_1 = 100
    n_2 = 300
    d = 3

    X_1 = np.random.uniform(size = (n_1, d))
    X_2 = np.random.normal(size = (n_2, d))

    kernel_X = 'gaussian'
    q_X = 0.5

    # Create the gram matrix using the function
    gram_matrix = compute_gram_matrix(X_1, X_2, kernel_X, q_X)

    # Create the distance matrix using a loop
    distance_matrix = np.zeros((n_1, n_2))
    for i in range(n_1):    
        for j in range(n_2):
            distance_matrix[i,j] = np.sum((X_1[i,:] - X_2[j,:])**2)
    bandwidth = np.sqrt(np.quantile(distance_matrix[(distance_matrix > 0)], q_X))

    # # Create the gram matrix using a loop
    gram_matrix_loop = np.zeros((n_1, n_2)) 
    for i in range(n_1):
        for j in range(n_2):
            gram_matrix_loop[i,j] = np.exp(-distance_matrix[i,j]/(2*bandwidth**2))

    # Check that the two distance matrices are the same
    np.testing.assert_allclose(gram_matrix, gram_matrix_loop)


# From compute_statistic.py 
from knit.compute_statistic import centre_rows_and_columns
def test_centre_rows_and_columns():
    A = centre_rows_and_columns(np.ones((10, 10)))
    assert np.allclose(A, np.zeros((10,10)))

    A = centre_rows_and_columns(np.random.normal(size = (10, 10)))
    assert np.allclose(np.mean(A, axis = 1), np.zeros(10))
    assert np.allclose(np.mean(A, axis = 0), np.zeros(10))



from knit.run_test import run_test

def test_run_test():
    X = np.random.normal(size = (300, 2))
    Y = np.random.normal(size = (300, 1))
    p, t = run_test(X, Y, kernel_X='laplace')
    assert p <= 1
    assert t > 0


def test_run_test():
    X = np.random.normal(size = (300, 2))
    Y = (np.random.normal(size = (300, 1)) < 0.1)*1
    p, t = run_test(X, Y)
    assert p <= 1
    assert t < 10