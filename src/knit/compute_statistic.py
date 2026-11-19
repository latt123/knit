## Functions to Compute statistic for independence test
import numpy as np
from scipy.sparse.linalg import eigs


def compute_test_statistic_from_gram_matrices(
        K_X_train_train:np.array, K_X_test_train:np.array,
        K_Y_train_train:np.array, K_Y_test_test:np.array, 
        projection_X:str, truncation_X:int, truncation_e:int
        ) -> float:
    """
    Compute test statistic from gram matrices

    Args:
        - K_X_train_train (np.array) : Gram matrix between X train set and X train set
        - K_X_test_train (np.array) : Gram matrix between X test set and X train set
        - K_Y_train_train : Gram matrix between Y train set and Y train set, to be used in projection_X = 'pls', otherwise None
        - K_Y_test_test : Gram matrix between Y test set 
        - projection_X (str) : Projection method for X. Options: 'pcr', 'pls'
        - truncation_X (int) : Number of directions on which to project the embedding of X to compute the test statistic
        - truncation_e (int) : Number of directions on which to project the embedding of residual to compute the test statistic


    Returns:
        - test_stat (float) : Test statistic
        - A (np.array) : Projection of embedding of X test set onto principal directions. Each column is projection in one direction.
        - B (np.array) : Projection of embedding of Y test set onto principal directions. Each column is projection in one direction.  
    
    
    """
    # Compute A tilde - matrix such that f^YX_s = sum_i^n A_tilde_is embX(X_i) for f^YX eigenvalue of Sigma^XY Sigma^YX
    # Computed only on train sets
    A_tilde = compute_A_tilde(K_X_train_train, K_Y_train_train, projection_X, truncation_X)

    # Compute A - matrix such that A_is = < embX (X_i), f^YX_s >
    A = centre_rows_and_columns(K_X_test_train)@A_tilde

    # Compute P_X 
    P_X = A@np.linalg.inv(A.T@A)@A.T

    # Compute matrix of residues
    n_test =  K_X_test_train.shape[0]
    L_epsilon = (1/n_test)*centre_rows_and_columns((np.eye(n_test) - P_X)@K_Y_test_test@(np.eye(n_test) - P_X))

    # Compute B_tilde - matrix such that f^{epsilon}_t = sum_i^n B_tilde_it embY(Y_i) for f^{epsilon} eigenvalue of Sigma^{epsilon}
    vals, vecs = eigs(L_epsilon, truncation_e, v0 = np.ones(n_test), which = 'LR')
    B_tilde = vecs.real
    B_tilde= B_tilde/np.sqrt(np.diag(B_tilde.T@centre_rows_and_columns(K_Y_test_test)@B_tilde).reshape(1, -1))

    # Compute B, matrix such that B_it = < embY(Y_i), f^{epsilon}_t >
    B = centre_rows_and_columns(K_Y_test_test)@B_tilde 

    # Compute P_e
    diag_inv_epsilon = np.diag(vals.real**(-1))
    P_e = (1/n_test)*B@diag_inv_epsilon@B.T

    # Compute Test Stat
    test_stat = n_test*np.trace(P_X@P_e) 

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


def compute_A_tilde(
        K_X_train_train: np.array, K_Y_train_train,
        projection_X:str, truncation_X:int,
        ) -> np.array:    
    """
    Compute matrix A^V as define in algorithm in paper. The coefficents such that f_s = sum_i^n A^V_is embX(X_i)

    Args:
        - K_X_train_train (np.array) : Gram matrix between X train set and X train set
        - K_Y_train_train (np.array) : Gram matrix between Y train set and Y train set, to be used in projection_X = 'pls', Otherwise None
        - projection_X (str) : Projection method for X. Either 'pcr', 'pls'
        - truncation_X (int) : Number of directions on which to project the embedding of X to compute the test statistic. Will be the number of columns of A^V.

    Returns:
        - A_tilde (np.array) : Matrix A^V as defined in algorithm with number of columns equal to truncation_X
    """

    # Compute size of train set
    n_train = K_X_train_train.shape[0]
    centered_K_X_train_train = centre_rows_and_columns(K_X_train_train)

    # Compute A^V as Computed by projeciton X from eigenvectors of gram matrices as defined in algorithm
    if projection_X == 'pcr':
        vals, vecs = eigs(1/n_train*centered_K_X_train_train, truncation_X, v0 = np.ones(n_train), which = 'LR')
    
    if projection_X == 'pls':
        vals, vecs = eigs((1/n_train**2)*centre_rows_and_columns(K_Y_train_train)@centered_K_X_train_train, truncation_X, v0 = np.ones(n_train), which = 'LR')
    A_tilde = vecs.real

    # Normalise Columns A^V
    A_tilde = A_tilde/np.sqrt(np.diag((A_tilde.T@centered_K_X_train_train@A_tilde)).reshape(1, -1)) # Normalise so eigenfunctions are unit

    return A_tilde
