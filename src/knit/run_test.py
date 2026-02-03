# Functions for running independence test
import numpy as np
from numpy.linalg import LinAlgError
from scipy.sparse.linalg import ArpackNoConvergence
from scipy.sparse.linalg import ArpackError
from scipy.sparse.linalg import eigs
from scipy.stats import chi2

from knit.compute_statistic import compute_test_statistic_from_gram_matrices


# Main function to run test
def run_test(
        X, Y, 
        kernel_X : str = 'gaussian', kernel_Y : str = 'gaussian', 
        quantiles_bandwidth_X : list = [0.5], quantiles_bandwidth_Y : list = [0.5], 
        projection_X : str = 'pcr', output_projections : bool = False, 
        truncation_X : int  = 4, truncation_e : int = 4,
        proportion_train_V : float = 0.3, proportion_train_W : float = 0.3
        ):
    """
    Compute the test statistic for an independence test between a variable X and Y. 

    Args:
        - X (np.array) : Input data for X, regressor variable (locations of spots/cells in SVG detection)
        - Y (np.array) : Input data for Y, response variable (transcript counts in SVG detection)
        - kernel_X (str) : Kernel function for X, string equal to 'gaussian', 'distance' or 'laplace'. If string doesn't match use 'distance'.
        - kernel_Y (str) : Kernel function for Y, string equal to 'gaussian', 'distance' or 'laplace'. If string doesn't match use 'distance'.
        - quantiles_bandwidth_X (list) : List of quantile of the distance matrix for X to use as bandwidth for kernel X
        - quantiles_bandwidth_Y (list) : List of quantile of the distance matrix for Y to use as bandwidth for kernel Y
        - projection_X (str) : Projection method for X, either 'pcr' or 'pls'
        - output_projections (bool) : Whether to output the projections of X and Y
        - truncation_X (int) : Number of directions on which to project the embedding of X to compute the test statistic
        - truncation_e (int) : Number of directions on which to project the embedding of residual to compute the test statistic
        - proportion_train_V (float) : Proportion of data to use for train set V
        - proportion_train_W (float) : Proportion of data to use for train set W        
    
        
            
    Returns:
        - pval_agg (float) : p value aggregated over quantiles of bandwidth_X and bandwidth_Y 
        - max_test_stat (np.array) : maximum test statistic over quantiles of bandwidth_X and bandwidth_Y (for determining rank of gene in SVG detection when pval is 0)
        - pval_array (np.array) : Array of p values for each quantile of bandwidth_X and bandwidth_Y
        - X_test (if output_projections == True) : X test set used to compute test statistic, each row of A/B coresponds to an observation/row of X test
        - Y_test (if output_projections == True) : Y test set used to compute test statistic, each row of A/B coresponds to an observation/row of Y test
        - A_ouput (if output_projections == True) (np.array) : Projection of embedding of X test set onto principal directions. Each column is projection in one direction.
        - B_output (if output_projections == True) (np.array) : Projection of embedding of Y test set onto principal directions. Each column is projection in one direction.   
    
        

    """
    # Check shape of X and Y
    if X.shape[0] != Y.shape[0]:
        raise ValueError("X and Y must have the same number of observations")
    
    if len(X.shape) == 1:
        X = X.reshape(-1,1)

    if len(Y.shape) == 1:
        Y = Y.reshape(-1,1)

    # Split X and Y into 2 train and test sets
    X_train_V, Y_train_V, X_train_W, Y_train_W, X_test, Y_test = split_train_test_sets(X, Y, proportion_train_V, proportion_train_W)

    # Compute distance matrices between sets that will need to compute bandwidths and kernels
    D_X_VV, D_X_WV, D_X_testV, D_Y_VV, D_Y_WW, D_Y_testW = compute_distance_matrices_from_train_test_sets(X_train_V, Y_train_V, X_train_W, Y_train_W, X_test, Y_test, projection_X)

    # Determine the quantile values to use as bandwidths using train set X VV
    bandwidth_X_values = np.quantile(D_X_VV, quantiles_bandwidth_X)
    bandwidth_Y_values = np.quantile(D_Y_WW, quantiles_bandwidth_Y)

    # Check whether all quantiles are zero, if so use single mean bandwidth?
    if np.max(bandwidth_X_values) == 0:
        bandwidth_X_values = np.quantile(D_X_VV[(D_X_VV > 0)], quantiles_bandwidth_X)

    if np.max(bandwidth_Y_values) == 0:
        bandwidth_Y_values = np.quantile(D_Y_WW[(D_Y_WW > 0)], quantiles_bandwidth_Y)  

    # Arrays to stock test statistic for each value of bandwidth_X and bandwidth_Y
    test_stat_array = np.zeros((len(quantiles_bandwidth_X), len(quantiles_bandwidth_Y)))

    # Run test for each value of bandwidth_X and bandwidth_Y 
    i = 0
    for bandwidth_X in bandwidth_X_values:
        # May be quantiles of distance matrix that are equal to zero, in this case we do not compute the test statistic and the pvalue will be 1. Therefore not influencing the aggregated pvalue.
        if bandwidth_X !=0: 
            j = 0
            for bandwidth_Y in bandwidth_Y_values:
                # May be quantiles of distance matrix that are equal to zero, in this case we do not compute the test statistic and the pvalue will be 1. Therefore not influencing the aggregated pvalue.
                if bandwidth_Y != 0: 
                
                    # Compute gram matrics in this case
                    K_VV, K_WV, K_testV, L_VV, L_WW, L_testW = compute_gram_matrices_from_distance_matrices(D_X_VV, D_X_WV, D_X_testV, D_Y_VV, D_Y_WW, D_Y_testW, projection_X, kernel_X, kernel_Y, bandwidth_X, bandwidth_Y)

                    try:
                        # Compute Test Stat and output projections
                        test_stat, A, B = compute_test_statistic_from_gram_matrices(K_VV, K_WV, L_WW, K_testV, L_testW, L_VV, projection_X, truncation_X, truncation_e)

                    # Continue if ArpackNoConvergence but continue for other value of bandwidth
                    except ArpackError:
                        test_stat = 0
                        A = np.zeros((X_test.shape[0], truncation_X))
                        B = np.zeros((Y_test.shape[0], truncation_e))
                        continue
                        

                        # Continue if LinAlgError but continue for other value of bandwidth
                    except LinAlgError:
                        test_stat = 0
                        A = np.zeros((X_test.shape[0], truncation_X))
                        B = np.zeros((Y_test.shape[0], truncation_e))
                        continue

                    # Continue if ArpackNoConvergence but continue for other value of bandwidth
                    except ArpackNoConvergence:
                        test_stat = 0
                        A = np.zeros((X_test.shape[0], truncation_X))
                        B = np.zeros((Y_test.shape[0], truncation_e))
                        continue

                    # If test stat is largest so far, store A and B for output
                    if output_projections: 
                        if test_stat > np.max(test_stat_array):
                            A_output = A
                            B_output = B

                    # Store test stat
                    test_stat_array[i,j] = test_stat

                j += 1                
        i+= 1

    # Calculated the aggreagated pvalue and pvalue for each test stat in array
    pval_agg, pval_array = compute_and_aggregate_pvalue_for_test_stat(test_stat_array, truncation_X, truncation_e)

    # Compute the maximum test statistic
    max_test_stat = np.max(test_stat_array)
        
    if output_projections:
        return pval_agg, max_test_stat, pval_array, X_test, Y_test, A_output, B_output
    else:
        return pval_agg, max_test_stat, pval_array


# Functions used to seperate steps of test
def split_train_test_sets(
        X:np.array, Y:np.array,
        proportion_train_V : float = 0.3, proportion_train_W : float = 0.3
        ):
    """
    Split the paired data X and Y into 2 train sets and 1 test set. 

    Args:
        - X (np.array) : Input data for X, regressor variable (locations of spots/cells in SVG detection)
        - Y (np.array) : Input data for Y, response variable (transcript counts in SVG detection)
        - proportion_train_V (float) : Proportion of data to use for train set V
        - proportion_train_W (float) : Proportion of data to use for train set W
    
    Returns:
        - X_train_V (np.array) : Train set 'V' for X
        - Y_train_V (np.array) : Train set 'V' for Y
        - X_train_W (np.array) : Train set 'W' for X
        - Y_train_W (np.array) : Train set 'W' for Y
        - X_test (np.array) : Test set for X
        - Y_test (np.array) : Test set for Y

    """ 
    
    # Set n to be number of oberservations
    n= X.shape[0]

    # Generate n samples of uniform(0,1) to determine indices of the train and test sets
    groups = np.random.uniform(size = n)

    # Set train set V to obervations with groups less than proportion_train_V
    X_train_V = X[groups < proportion_train_V,:]
    Y_train_V = Y[groups < proportion_train_V]
    
    # Set train set W to obervations with groups greater than proportion_train_V and less than proportion_train_V + proportion_train_W
    X_train_W = X[(groups > proportion_train_V)*(groups < proportion_train_V + proportion_train_W)]
    Y_train_W = Y[(groups > proportion_train_V)*(groups < proportion_train_V + proportion_train_W)]
    
    # Set test set to be observations with groups greater than proportion_train_V + proportion_train_W
    X_test = X[(groups > proportion_train_V + proportion_train_W)]
    Y_test = Y[(groups > proportion_train_V + proportion_train_W)]

    return X_train_V, Y_train_V, X_train_W, Y_train_W, X_test, Y_test

def compute_distance_matrices_from_train_test_sets(
        X_train_V:np.array, Y_train_V:np.array, X_train_W:np.array,
        Y_train_W:np.array, X_test:np.array, Y_test:np.array,
        projection_X : str = 'pcr'
        ):
    """
    Compute distances matrices that will need to compute bandwidths and kernels for test statistic

    Args:
        - X_train_V (np.array) : X train set V
        - Y_train_V (np.array) : Y train set V
        - X_train_W (np.array) : X train set W
        - Y_train_W (np.array) : Y train set W
        - X_test (np.array) : X test set
        - Y_test (np.array) : Y test set
        - projection_X (str) : Projection method for X, either 'pcr' or 'pls'. If 'pls', also compute distance matrix for Y train set V

    Returns:
        - 

    """

    # Compute distance matrices between sets 
    D_X_VV = compute_distance_matrix(X_train_V, X_train_V)
    D_X_WV = compute_distance_matrix(X_train_W, X_train_V)
    D_X_testV = compute_distance_matrix(X_test, X_train_V)

    # Distance matrix that only need if projection is PLS
    if projection_X == 'pls':
        D_Y_VV = compute_distance_matrix(Y_train_V, Y_train_V)
    else:
        D_Y_VV = None

    D_Y_WW = compute_distance_matrix(Y_train_W, Y_train_W)
    D_Y_testW = compute_distance_matrix(Y_test, Y_train_W)

    return D_X_VV, D_X_WV, D_X_testV, D_Y_VV, D_Y_WW, D_Y_testW

def compute_gram_matrices_from_distance_matrices(
        D_X_VV:np.array, D_X_WV:np.array, D_X_testV:np.array, 
        D_Y_VV, D_Y_WW:np.array, D_Y_testW:np.array, 
        projection_X:str, 
        kernel_X:str, kernel_Y:str, 
        bandwidth_X:float, bandwidth_Y:float
        ): 
    """
    Compute gram matrices that will need to compute test statistic from distance matrices and bandwidths

    Args: 
        - D_X_VV (np.array) : Distance matrix between X train set V and X train set V
        - D_X_WV (np.array) : Distance matrix between X train set W and X train set V
        - D_X_testV (np.array) : Distance matrix between X test set and X train set V
        - D_Y_VV : Distance matrix between Y train V and Y train V (only if projection_X == 'pls'), None otherwise
        - D_Y_WW (np.array) : Distance matrix between Y train set W and Y train set W
        - D_Y_testW (np.array) : Distance matrix between Y test set and Y train set W
        - projection_X (str) : Projection method for X, either 'pcr' or 'pls'
        - kernel_X (str) : Kernel function for X
        - kernel_Y (str) : Kernel function for Y
        - bandwidth_X (float) : Bandwidth for X
        - bandwidth_Y (float) : Bandwidth for Y
    
    Returns:
        - K_VV (np.array) : Gram matrix between X train set V and X train set V using kernel X and bandwidth X
        - K_WV (np.array) : Gram matrix between X train set W and X train set V
        - K_testV (np.array) : Gram matrix between X test set and X train set V
        - L_VV : Gram matrix between Y train V and Y train V (only if projection_X == 'pls'), None otherwise
        - L_WW (np.array) : Gram matrix between Y train set W and Y train set W
        - L_testW (np.array) : Gram matrix between Y test set and Y train set W

    """

    # Compute gram matrics in this case
    K_VV = compute_gram_matrix_from_distance_matrix(D_X_VV, kernel_X, bandwidth_X)
    K_WV = compute_gram_matrix_from_distance_matrix(D_X_WV, kernel_X, bandwidth_X)
    L_WW = compute_gram_matrix_from_distance_matrix(D_Y_WW, kernel_Y, bandwidth_Y)
    K_testV = compute_gram_matrix_from_distance_matrix(D_X_testV, kernel_X, bandwidth_X)
    L_testW = compute_gram_matrix_from_distance_matrix(D_Y_testW, kernel_Y, bandwidth_Y) 

    if projection_X == 'pls':
        L_VV = compute_gram_matrix_from_distance_matrix(D_Y_VV, kernel_Y, bandwidth_Y)
    else:
        L_VV = None

    return K_VV, K_WV, K_testV, L_VV, L_WW, L_testW

def compute_and_aggregate_pvalue_for_test_stat(
        test_stat_array:np.array, truncation_X:int, truncation_e:int
        ):
    """
    Compute p value for each test statistic in test_stat_array. Aggregate and correct the pvalues to return a single p value

    Args: 
        - test_stat_array (np.array | float) : Array of or single test statistics
        - truncation_X (int) : Truncation for X used to calculate test statistic
        - truncation_e (int) : Truncation for e used to calculate test statistic

    Returns:
        - pval_agg (float) : Aggregated p value for test_stat_array
        - pval_array (np.array) : Array of p values correponding to array of test statistic

    """

    n_tests = test_stat_array.shape[0]*test_stat_array.shape[1]

    # Calculated pvalue for each combination of bandwidths
    pval_array = chi2.sf(test_stat_array, df = truncation_X*truncation_e)

    # Aggregate the pvals
    pval_agg = np.min((np.min(pval_array)*n_tests,1))

    return pval_agg, pval_array

def compute_distance_matrix(
        X_1:np.array, X_2:np.array
        ) -> np.array:
    """
    Compute distance matrix between matrices of oberservations X_1 and X_2. Matrices must have same number of columns (dimension of oberservation.)

    Args:
        - X_1 (np.array) : Matrix of oberservations
        - X_2 (np.array) : Matrix of oberservations
    
    Returns:
        - gram_matrix (np.array) : Distance matrix
    
    """
    # Compute number of oberservations and format input so also works for vectors
    n_1 = X_1.shape[0]
    n_2 = X_2.shape[0]
    X_1 = X_1.reshape(n_1, -1)   # so also works for X_1 input that are vectors
    X_2 = X_2.reshape(n_2, -1)   # so also works for X_2 input that are vectors
    
    # Compute distance matrix
    distance_matrix = (np.diag(X_1@X_1.T).reshape(n_1, 1) + np.diag(X_2@X_2.T).reshape(1, n_2) - 2*X_1@X_2.T)

    return distance_matrix 

def compute_gram_matrix_from_distance_matrix(
        distance_matrix:np.array, kernel:str, bandwidth:float
        ) -> np.array:
    """ 
    Compute gram_matrixmatrix from a distance matrix with respect to given kernel and bandwidth. If string doesn't match 'gaussian', 'distance', 'laplace' then return for distance.

    Args:
        - distance_matrix (np.array) : Distance matrix
        - kernel (str) : Kernel function or name of kernel function. Options for name: 'gaussian', 'distance', 'laplace'
        - bandwidth (float) : Bandwidth of kernel function

    Returns:    
        - gram_matrix(np.array) : Gram matrix

    """

    if kernel == 'gaussian':
        gram_matrix = np.exp(-distance_matrix/(2*bandwidth**2))   


    if kernel == 'laplace':
        gram_matrix = np.exp(-np.sqrt(distance_matrix)/bandwidth)

    if kernel == 'distance':
        gram_matrix = distance_matrix/bandwidth

    return gram_matrix

