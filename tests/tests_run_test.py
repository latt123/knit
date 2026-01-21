import numpy as np

from knit.run_test import split_train_test_sets
def test_split_train_test_sets():

    X = np.ones((1000, 2))
    Y = np.ones((X.shape[0], 1))
    X_train_V, Y_train_V, X_train_W, Y_train_W, X_test, Y_test = split_train_test_sets(X, Y)      

    assert X_train_V.shape[0] + X_train_W.shape[0] + X_test.shape[0] == X.shape[0]

    assert Y_train_V.shape[0] + Y_train_W.shape[0] + Y_test.shape[0] == Y.shape[0]


# from run_test import compute_distance_matrices_from_train_test_sets

# def test_compute_distance_matrices_from_train_test_sets():
#     X = np.ones((1000, 2))
#     Y = np.ones((X.shape(0), 1))
#     X_train_V, Y_train_V, X_train_W, Y_train_W, X_test, Y_test = split_train_test_sets(X, Y)      
#     D_X_VV, D_X_WV, D_X_testV, D_Y_VV, D_Y_WW, D_Y_testW = compute_distance_matrices_from_train_test_sets(X_train_V, Y_train_V, X_train_W, Y_train_W, X_test, Y_test, 'pls')

#     assert D_Y_VV == None

#     assert D_X_VV[0,0] == 



