## Functions to determine statistic for independence test
import numpy as np
from scipy.sparse.linalg import eigs


def compute_test_statistic_from_gram_matrices(
        K_VV:np.array, K_WV:np.array,
        L_WW:np.array, K_testV:np.array, L_testW:np.array, 
        L_VV : np.array | None, projection_X:str, 
        truncation_X:int, truncation_e:int
        ) -> float:
    """
    Compute test statistic from gram matrices

    Args:
        - K_VV (np.array) : Gram matrix between X train set V and X train set V
        - K_WV (np.array) : Gram matrix between X train set W and Y train set V
        - L_WW (np.array) : Gram matrix between Y train set W and Y train set W
        - K_testV (np.array) : Gram matrix between X test set and X train set V
        - L_testW (np.array) : Gram matrix between Y test set and Y train set W
        - projection_X (str) : Projection method for X. Options: 'pcr', 'pls'
        - L_VV (np.array | None) : Gram matrix between Y train set V and Y train set V, to be used in projection_X = 'pls'
        - truncation_X (int) : Number of directions on which to project the embedding of X to compute the test statistic
        - truncation_e (int) : Number of directions on which to project the embedding of residual to compute the test statistic


    Returns:
        - test_stat (float) : Test statistic
        - A (np.array) : Projection of embedding of X test set onto principal directions. Each column is projection in one direction.
        - B (np.array) : Projection of embedding of Y test set onto principal directions. Each column is projection in one direction.  
    
    
    """
    # Determine A^V, matrix as defined in algorithm in paper
    A_V = compute_A_V(K_VV, L_VV, projection_X, truncation_X)

    # Determine B^W, matrix as defined in algorithm in paper
    B_W = compute_B_W(A_V, K_WV, L_WW, truncation_e)

    # Derermine A and B, matrices as defined in algorithm in paper
    A = centre_rows_and_columns(K_testV)@A_V
    B = centre_rows_and_columns(L_testW)@B_W

    # Determine P_V and P^epsilon, matrices in algorithm in paper
    n_test = K_testV.shape[0]
    P_V = A@np.linalg.inv(A.T@A)@A.T
    P_E = B @ np.linalg.inv(B.T@(np.eye(n_test) - P_V)@B) @ B.T

    # Determine Test Stat
    test_stat = n_test*np.trace(P_V@P_E) 

    return test_stat, A, B



def centre_rows_and_columns(A:np.array) -> np.array:
    """
    'Center' rows and columns of matrix A, so that mean of each row and column is 0.
    
    Args: 
        - A (np.array) : Input matrix
    
    Returns:    
        - (np.array) : Input matrix transformed with mean of each row and column set to 0
    """

    # Compute mean of each row and subtract from each row
    A = A - np.mean(A, axis = 1).reshape(-1, 1)

    # Compute mean of each column and subtract from each column
    A = A - np.mean(A, axis = 0).reshape(1, -1)

    return A


def compute_A_V(
        K_VV:np.array, L_VV:np.array | None,
        projection_X:str, truncation_X:int,
        ) -> np.array:    
    """
    Compute matrix A^V as define in algorithm in paper

    Args:
        - K_VV (np.array) : Gram matrix between X train set V and X train set V
        - L_VV (np.array | None) : Gram matrix between Y train set V and Y train set V, to be used in projection_X = 'pls'
        - projection_X (str) : Projection method for X. Either 'pcr', 'pls'
        - truncation_X (int) : Number of directions on which to project the embedding of X to compute the test statistic. Will be the number of columns of A^V.

    Returns:
        - A_V (np.array) : Matrix A^V as defined in algorithm with number of columns equal to truncation_X
    """

    # Compute size of train set V
    n_V = K_VV.shape[0]

    # Compute A^V as determined by projeciton X from eigenvectors of gram matrices as defined in algorithm
    if projection_X == 'pcr':
        vals, vecs = eigs(1/n_V*centre_rows_and_columns(K_VV), truncation_X, v0 = np.ones(n_V), which = 'LR')
    
    if projection_X == 'pls':
        vals, vecs = eigs((1/n_V**2)*centre_rows_and_columns(L_VV)@centre_rows_and_columns(K_VV), truncation_X, v0 = np.ones(n_V), which = 'LR')
    A_V = vecs.real

    # Normalise Columns A^V
    A_V = A_V/np.sqrt(np.diag((A_V.T@centre_rows_and_columns(K_VV)@A_V)).reshape(1, -1)) # Normalise so eigenfunctions are unit

    return A_V


def compute_B_W(
        A_V:np.array, K_WV:np.array, L_WW:np.array, truncation_e:int
        ) -> np.array:
    """
    Compute matrix B^W as defined in algorithm in paper

    Args: 
        - A_V (np.array) : Matrix A^V as defined in algorithm with number of columns equal to truncation_X, obtained from function compute_A_V
        - K_WV (np.array) : Gram matrix between X train set W and X train set V
        - L_WW (np.array) : Gram matrix between Y train set W and Y train set W
        - truncation_e (int) : Number of directions on which to project the embedding of residual to compute the test statistic. Will be the number of columns of B^W.

    Returns:
        - B_W (np.array) : Matrix B^W as defined in algorithm with number of columns equal to truncation_e

    """

    # Compute size of train set W
    n_W = L_WW.shape[0]

    # Compute matrix L^epsilon_W as defined in algorithm
    A_WV = centre_rows_and_columns(K_WV)@A_V
    P_WV = A_WV@np.linalg.inv(A_WV.T@A_WV)@A_WV.T
    L_epsilon_W = (np.ones(n_W) - P_WV)@L_WW@(np.ones(n_W) - P_WV)

    # Compute B^W from eigenvectors of matrix L^epsilon as defined in algorithm
    vals, vecs = eigs((1/n_W)*centre_rows_and_columns(L_epsilon_W), truncation_e, v0 = np.ones(n_W), which = 'LR')
    B_W = vecs.real

    # Normalise Columns B^W
    B_W = B_W/np.sqrt(np.diag(B_W.T@centre_rows_and_columns(L_WW)@B_W).reshape(1, -1))

    return B_W