import numpy as np
from scipy.stats import chi2


# From run_test.py - Test functions used to seperate steps of test
from knit.run_test import split_train_test_sets
def test_split_train_test_sets():
    # Set X and Y as arrays of ones and apply function
    X = np.ones((1000, 2))
    Y = np.ones((X.shape[0], 1))
    X_train_V, Y_train_V, X_train_W, Y_train_W, X_test, Y_test = split_train_test_sets(X, Y)      
    
    # Test whether all observations are in one the the sets
    assert X_train_V.shape[0] + X_train_W.shape[0] + X_test.shape[0] == X.shape[0]
    assert Y_train_V.shape[0] + Y_train_W.shape[0] + Y_test.shape[0] == Y.shape[0]

from knit.run_test import compute_distance_matrices_from_train_test_sets
def test_compute_distance_matrices_from_train_test_sets():
    # Create the test and train sets needed to run the function from X and Y randomly generated
    X = np.random.uniform(-1 ,1, size = (1000,2))
    Y = np.random.normal(0, 1, size = (X.shape[0], 1))
    X_train_V, Y_train_V, X_train_W, Y_train_W, X_test, Y_test = split_train_test_sets(X, Y)      

    # Run the funciton on these train sets
    D_X_VV, D_X_WV, D_X_testV, D_Y_VV, D_Y_WW, D_Y_testW = compute_distance_matrices_from_train_test_sets(X_train_V, Y_train_V, X_train_W, Y_train_W, X_test, Y_test, 'pcr')

    # Test one element of each distance matrix
    np.testing.assert_approx_equal(D_X_VV[20,30], np.sum((X_train_V[20,:] - X_train_V[30,:])**2))
    np.testing.assert_approx_equal(D_X_WV[43,27], np.sum((X_train_W[43,:] - X_train_V[27,:])**2))
    np.testing.assert_approx_equal(D_X_testV[81,19], np.sum((X_test[81,:] - X_train_V[19,:])**2))
    np.testing.assert_approx_equal(D_Y_WW[100,3], np.sum((Y_train_W[100,:] - Y_train_W[3,:])**2))
    np.testing.assert_approx_equal(D_Y_testW[99,1], np.sum((Y_test[99,:] - Y_train_W[1,:])**2))

    # Running the test with pcr projection means that this matrix is None
    assert D_Y_VV == None


from knit.run_test import compute_gram_matrices_from_distance_matrices  
def test_compute_gram_matrices_from_distance_matrices():
    # Create distance matrix needed to run the function from the test and train sets of X and Y randomly generated
    X = np.random.uniform(-1 ,1, size = (1000,2))
    Y = np.random.normal(0, 1, size = (X.shape[0], 1))
    X_train_V, Y_train_V, X_train_W, Y_train_W, X_test, Y_test = split_train_test_sets(X, Y)      
    D_X_VV, D_X_WV, D_X_testV, D_Y_VV, D_Y_WW, D_Y_testW = compute_distance_matrices_from_train_test_sets(X_train_V, Y_train_V, X_train_W, Y_train_W, X_test, Y_test, 'pcr')

    # Set bandwidth X and Y
    kernel_X = 'gaussian'
    kernel_Y = 'gaussian'
    bandwidth_X = 1
    bandwidth_Y = 1

    # Run the funciton on these distance matrices - use gaussian kernels
    K_VV, K_WV, K_testV, L_VV, L_WW, L_testW = compute_gram_matrices_from_distance_matrices(D_X_VV, D_X_WV, D_X_testV, D_Y_VV, D_Y_WW, D_Y_testW, 'pcr', kernel_X, kernel_Y, bandwidth_X, bandwidth_Y)

    # Test one element of each matrix
    np.testing.assert_approx_equal(K_VV[20,30], np.exp(-D_X_VV[20,30]/(2*bandwidth_X**2)))
    np.testing.assert_approx_equal(K_WV[43,27], np.exp(-D_X_WV[43,27]/(2*bandwidth_X**2)))
    np.testing.assert_approx_equal(K_testV[81,19], np.exp(-D_X_testV[81,19]/(2*bandwidth_X**2)))
    np.testing.assert_approx_equal(L_WW[99,1], np.exp(-D_Y_WW[99,1]/(2*bandwidth_Y**2)))
    np.testing.assert_approx_equal(L_testW[99,1], np.exp(-D_Y_testW[99,1]/(2*bandwidth_Y**2)))

    # Running the test with pcr projection means that this matrix is None
    assert L_VV == None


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
    assert pval_array[2,3] == 1 - chi2.cdf(test_stat_array[2,3], df = truncation_X*truncation_e)


from knit.run_test import compute_distance_matrix
def test_compute_distance_matrix():
    n_1 = 100
    n_2 = 300
    d = 3

    X_1 = np.random.uniform(size = (n_1, d))
    X_2 = np.random.normal(size = (n_2, d))

    # Create the distance matrix using the function
    distance_matrix = compute_distance_matrix(X_1, X_2)

    # Create the distance matrix using a loop
    distance_matrix_loop = np.zeros((n_1, n_2)) 
    for i in range(n_1):
        for j in range(n_2):
            distance_matrix_loop[i,j] = np.sum((X_1[i,:] - X_2[j,:])**2)

    # Check that the two distance matrices are the same
    np.testing.assert_allclose(distance_matrix, distance_matrix_loop)


from knit.run_test import compute_gram_matrix_from_distance_matrix
def test_compute_gram_matrix_from_distance_matrix():
    n_1 = 100
    n_2 = 300
    d = 3

    X_1 = np.random.uniform(size = (n_1, d))
    X_2 = np.random.normal(size = (n_2, d))

    kernel_X = 'gaussian'
    bandwidth_X = 1

    # Create the distance matrix using the function
    distance_matrix = compute_distance_matrix(X_1, X_2)
    gram_matrix = compute_gram_matrix_from_distance_matrix(distance_matrix, kernel_X, bandwidth_X)

    # Create the distance matrix using a loop
    gram_matrix_loop = np.zeros((n_1, n_2)) 
    for i in range(n_1):
        for j in range(n_2):
            gram_matrix_loop[i,j] = np.exp(-np.sum((X_1[i,:] - X_2[j,:])**2)/2*bandwidth_X**2)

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