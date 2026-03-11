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
        kernel_X : str = 'laplace', kernel_Y : str = 'gaussian', 
        quantiles_bandwidth_X : list | float = [0.01, 0.1, 0.5], quantiles_bandwidth_Y : list | float = [0.25, 0.5, 0.75], 
        projection_X : str = 'pls', output_projections : bool = False, 
        truncation_X : int  = 2, truncation_e : int = 2,
        proportion_train_V : float = 0.3, proportion_train_W : float = 0.3,
        bandwidth_X_values : list | float = None, bandwidth_Y_values : list | float = None
        ):
    """
    Compute the test statistic for an independence test between a variable X and Y. 

    Args:
        - X (np.array) : Input data for X, regressor variable (locations of spots/cells in SVG detection)
        - Y (np.array) : Input data for Y, response variable (transcript counts in SVG detection)
        - kernel_X (str) : Kernel function for X, string equal to 'gaussian', 'distance', 'student' or 'laplace'. Or string equal to 'gaussianZI', 'distanceZI', 'studentZI' or 'laplaceZI' for zero inflated version. 
        - kernel_Y (str) : Kernel function for X, string equal to 'gaussian', 'distance', 'student' or 'laplace'. Or string equal to 'gaussianZI', 'distanceZI', 'studentZI' or 'laplaceZI' for zero inflated version. 
        - quantiles_bandwidth_X (list) : List of quantile of NONZERO values of the distance matrix for X to use as bandwidth for kernel X
        - quantiles_bandwidth_Y (list) : List of quantile of NONZERO values of the distance matrix for Y to use as bandwidth for kernel Y
        - projection_X (str) : Projection method for X, either 'pcr' or 'pls'
        - output_projections (bool) : Whether to output the projections of X and Y
        - truncation_X (int) : Number of directions on which to project the embedding of X to compute the test statistic
        - truncation_e (int) : Number of directions on which to project the embedding of residual to compute the test statistic
        - proportion_train_V (float) : Proportion of data to use for train set V
        - proportion_train_W (float) : Proportion of data to use for train set W        
        - bandwidth_X_values (list) : List of bandwidths to use as bandwidth for kernel X
        - bandwidth_Y_values (list) : List of bandwidths to use as bandwidth for kernel X
    
        
            
    Returns:
        - pval_agg (float) : p value aggregated over quantiles of bandwidth_X and bandwidth_Y 
        - max_test_stat (np.array) : maximum test statistic over quantiles of bandwidth_X and bandwidth_Y (for determining rank of gene in SVG detection when pval is 0)
        - pval_array (if output_projections == True) (np.array) : Array of p values for each quantile of bandwidth_X and bandwidth_Y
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

    # Compute bandwidth values

    if bandwidth_X_values is None:
        bandwidth_X_values = compute_bandwidth_values(X_train_V, quantiles_bandwidth_X)
    elif type(bandwidth_X_values) == float:
        bandwidth_X_values = [bandwidth_X_values]

    if bandwidth_Y_values is None:
        bandwidth_Y_values = compute_bandwidth_values(Y_train_W, quantiles_bandwidth_Y)
    elif type(bandwidth_X_values) == float:
        bandwidth_X_values = [bandwidth_X_values]

    # Arrays to stock test statistic for each value of bandwidth_X and bandwidth_Y
    test_stat_array = np.zeros((len(bandwidth_X_values), len(bandwidth_Y_values)))

    # Arrays to store outputs
    A_output = np.zeros((len(bandwidth_X_values), len(bandwidth_Y_values), X_test.shape[0], truncation_X))
    B_output = np.zeros((len(bandwidth_X_values), len(bandwidth_Y_values), X_test.shape[0], truncation_e))

    # Run test for each value of bandwidth_X and bandwidth_Y 
    i = 0
    for bandwidth_X in bandwidth_X_values:
        j = 0
        for bandwidth_Y in bandwidth_Y_values:
            # Compute gram matrics in this case
            K_VV, K_WV, K_testV, L_VV, L_WW, L_testW = compute_gram_matrices_from_train_test_split(X_train_V, Y_train_V, X_train_W, Y_train_W, X_test, Y_test, kernel_X, kernel_Y, bandwidth_X, bandwidth_Y)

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
                A_output[i,j,:,:] = A
                B_output[i,j,:,:] = B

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
        return pval_agg, max_test_stat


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
    # Compute number of oberservations and format input so also works for vectors
    n = X.shape[0]
    X = X.reshape(n, -1)   # so also works for X input that are vectors
    Y = Y.reshape(n, -1)   # so also works for Y input that are vectors

    # Generate n samples of uniform(0,1) to determine indices of the train and test sets
    groups = np.random.uniform(size = n)

    # Set train set V to obervations with groups less than proportion_train_V
    X_train_V = X[groups < proportion_train_V]
    Y_train_V = Y[groups < proportion_train_V]
    
    # Set train set W to obervations with groups greater than proportion_train_V and less than proportion_train_V + proportion_train_W
    X_train_W = X[(groups > proportion_train_V)*(groups < proportion_train_V + proportion_train_W)]
    Y_train_W = Y[(groups > proportion_train_V)*(groups < proportion_train_V + proportion_train_W)]
    
    # Set test set to be observations with groups greater than proportion_train_V + proportion_train_W
    X_test = X[(groups > proportion_train_V + proportion_train_W)]
    Y_test = Y[(groups > proportion_train_V + proportion_train_W)]

    return X_train_V, Y_train_V, X_train_W, Y_train_W, X_test, Y_test


def compute_bandwidth_values(X, quantiles_bandwidth):
    """
    Compute bandwidth values for X

    Args:
        - X (np.array) : Input data for X, regressor variable (locations of spots/cells in SVG detection)
        - quantiles_bandwidth (list) : List of quantiles to compute bandwidth values for distance matrix of X

    Returns:
        - bandwidth_values (list): Bandwidth value to compute kernel on X
    """
    if type(quantiles_bandwidth) == float:
        quantiles_bandwidth = [quantiles_bandwidth]
    D_X = compute_distance_matrix(X,X)
    bandwidth_values = np.quantile(D_X[(D_X > 0)], quantiles_bandwidth)
    return bandwidth_values

def compute_gram_matrices_from_train_test_split(
    X_train_V:np.array, Y_train_V:np.array, X_train_W:np.array,
    Y_train_W:np.array, X_test:np.array, Y_test:np.array,
    kernel_X:str = 'gaussian', kernel_Y:str = 'gaussian', 
    bandwidth_X:float = 0.5, bandwidth_Y:float = 0.5
    ): 
    """
    Compute gram matrices that will need to test statistic

    Args:
        - X_train_V (np.array) : X train set V
        - Y_train_V (np.array) : Y train set V
        - X_train_W (np.array) : X train set W
        - Y_train_W (np.array) : Y train set W
        - X_test (np.array) : X test set
        - Y_test (np.array) : Y test set
        - projection_X (str) : Projection method for X, either 'pcr' or 'pls'. If 'pls', also compute distance matrix for Y train set V
        - kernel_X (str) : Kernel for X 
        - kernel_Y (str) : Kernel for Y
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
    K_VV = compute_gram_matrix(X_train_V, X_train_V, kernel_X, bandwidth_X)
    K_WV = compute_gram_matrix(X_train_W, X_train_V, kernel_X, bandwidth_X)
    L_WW = compute_gram_matrix(Y_train_W, Y_train_W, kernel_Y, bandwidth_Y)
    K_testV = compute_gram_matrix(X_test, X_train_V, kernel_X, bandwidth_X)
    L_testW = compute_gram_matrix(Y_test, Y_train_W, kernel_Y, bandwidth_Y) 
    L_VV = compute_gram_matrix(Y_train_V, Y_train_V, kernel_Y, bandwidth_Y)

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

def compute_gram_matrix(
        X_1:np.array, X_2:np.array, kernel:str = 'gaussian', bandwidth:float = 1
        ) -> np.array:
    """ 
    Compute gram_matrix between X_1 and X_2 with respect to given kernel and bandwidth.

    Args:
        - X_1 (np.array) : Matrix of obserervations
        - X_2 (np.array) : Matrix of obserervations
        - kernel (str) : Kernel function or name of kernel function. Options for name: 'gaussian', 'distance', 'laplace' 'student', 'gaussianZI', 'distanceZI', 'laplaceZI', 'studentZI'
        - bandwidth (float) : Bandwidth of kernel function

    Returns:    
        - gram_matrix(np.array) : Gram matrix

    """

    distance_matrix = compute_distance_matrix(X_1, X_2)
    if kernel == 'gaussian':
        gram_matrix = np.exp(-distance_matrix/(2*bandwidth**2))   

    if kernel == 'laplace':
        gram_matrix = np.exp(-np.sqrt(distance_matrix)/bandwidth)

    if kernel == 'distance':
        gram_matrix = distance_matrix/bandwidth

    if kernel == 'student':
        gram_matrix = 1/(1 + distance_matrix/(bandwidth**2))



    if kernel == 'gaussianZI':
        prop_zero = ((X_1[np.sum(X_1**2, axis = 1) == 0]).shape[0] + (X_2[np.sum(X_2**2, axis = 1) == 0]).shape[0])/(X_1.shape[0] + X_2.shape[0])
        gram_matrix = np.exp(-distance_matrix/(2*bandwidth**2))*(1 - prop_zero)**2 + np.sqrt(2)*(prop_zero)*(1 - prop_zero)*(np.exp(-np.sum(X_2**2, axis = 1).reshape(1, -1)/(2*bandwidth**2)) + np.exp(-np.sum(X_1**2, axis = 1).reshape(-1, 1)/(2*bandwidth**2))) + np.sqrt(4*np.pi)*bandwidth*prop_zero**2

    if kernel == 'laplaceZI':
        prop_zero = ((X_1[np.sum(X_1**2, axis = 1) == 0]).shape[0] + (X_2[np.sum(X_2**2, axis = 1) == 0]).shape[0])/(X_1.shape[0] + X_2.shape[0])
        gram_matrix = (1/(2*bandwidth))*(1-prop_zero)**2*np.exp(-np.sqrt(distance_matrix)/bandwidth) + (prop_zero)*(1 - prop_zero)*(np.exp(-np.sum(np.sqrt(X_2**2), axis = 1).reshape(1, -1)/(bandwidth)) + np.exp(-np.sum(np.sqrt(X_1**2), axis = 1).reshape(-1, 1)/(bandwidth))) + 2*bandwidth*prop_zero**2

    return gram_matrix



