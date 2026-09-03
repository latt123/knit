# Functions for running independence test
import numpy as np
from numpy.linalg import LinAlgError
from scipy.sparse.linalg import ArpackNoConvergence
from scipy.sparse.linalg import ArpackError
from scipy.sparse.linalg import eigs
from scipy.stats import chi2

from knit.compute_statistic import compute_test_statistic_from_gram_matrices


# Function to run SVG detection
def run_gene_SVG_detection(read_positions, transcript_counts
        ):
    """
    Compute a pvalue for independence of transcript counts and read positions. A low pvalue indicates dependence, the gene is spatially dependent. 
    Genes can be ranked by this pvalue to select the most spatially dependent genes.

    Args:
        - read_positions (array) : Array of read positions
        - transcript_counts (array) : Array of transcript counts

    Returns:
        - pval (float) : Pvalue for independence


    """

    X = read_positions
    Y = transcript_counts
    p, t = run_test(X, Y, quantiles_bandwidth_X=[0.1], quantiles_bandwidth_Y=[0.5]) 
    # if error with test
    if t > 10**10:
        p = 1
    return p


# Main function to run test
def run_test(
        X : np.array, Y : np.array, 
        kernel_X : str = 'laplace', kernel_Y : str = 'gaussian', 
        quantiles_bandwidth_X : list | float = [0.01, 0.1, 0.5], quantiles_bandwidth_Y : list | float = [0.25, 0.5, 0.75], 
        projection_X : str = 'pls', output_projections : bool = False, 
        truncation_X : int  = 2, truncation_e : int = 4,
        proportion_train : float = 0.3, index_train_set : None | list | np.array = None, centre_scale : bool = False
        ):
    """
    Compute the test statistic for an independence test between a variable X and Y. 

    Args:
        - X (np.array) : Input data for X, regressor variable (locations of spots/cells in SVG detection)
        - Y (np.array) : Input data for Y, response variable (transcript counts in SVG detection)
        - kernel_X (str) : Kernel function for X, string equal to 'gaussian', 'distance', 'student', 'laplace', 'cosine' or 'linear'. Or string equal to 'gaussianZI', 'distanceZI', 'studentZI' or 'laplaceZI' for zero inflated version. 
        - kernel_Y (str) : Kernel function for X, string equal to 'gaussian', 'distance', 'student', 'laplace', 'cosine' or 'linear'. Or string equal to 'gaussianZI', 'distanceZI', 'studentZI' or 'laplaceZI' for zero inflated version. 
        - quantiles_bandwidth_X (list) : List of quantile of NONZERO values of the distance matrix for X to use as bandwidth for kernel X
        - quantiles_bandwidth_Y (list) : List of quantile of NONZERO values of the distance matrix for Y to use as bandwidth for kernel Y
        - projection_X (str) : Projection method for X, either 'pcr' or 'pls'
        - output_projections (bool) : Whether to output the projections of X and Y
        - truncation_X (int) : Number of directions on which to project the embedding of X to compute the test statistic
        - truncation_e (int) : Number of directions on which to project the embedding of residual to compute the test statistic. If number of unique values in Y test is strictly less than truncation_e then use truncation_e = unique values of Y minus  1
        - proportion_train (float) : If train set index not provided, the proportion of data to use for train set
        - index_train_set (list) : List of booelians to use as train set
        - centre_scale (bool) : Whether to centre and scale X and Y
    
        
            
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

    # Check kernels don't limit truncation
    if (kernel_X in ['linear', 'distance', 'cosine'])&(truncation_X > X.shape[1]):
       raise ValueError('Warning: kernel_X is linear, distance or cosine so truncation_X must not exced dimension of X')

    if (kernel_Y in ['linear', 'distance', 'cosine'])&(truncation_e > Y.shape[1]):
       raise ValueError('Warning: kernel_Y is linear, distance or cosine so truncation_e must not exced dimension of Y')

    # Centre and scale
    if centre_scale:
        X = (X - np.mean(X, axis = 0))/np.std( (X - np.mean(X, axis = 0)), axis = 0)
        Y = (Y - np.mean(Y, axis = 0))/np.std( (Y - np.mean(Y, axis = 0)), axis = 0)
       

    # Split train and test sets
    if index_train_set is None:
        index_train_set = np.random.uniform(0, 1, X.shape[0]) < proportion_train


    X_train = X[index_train_set,:]
    Y_train = Y[index_train_set,:]
    X_test = X[index_train_set == False,:]
    Y_test = Y[index_train_set == False,:]
    

    # Check number of unique values in Y. If too low then will have issues with truncation.
    if len(np.unique(Y_test, axis = 0)) <= truncation_e:
        truncation_e = len(np.unique(Y_test, axis = 0)) - 1
        # print(f"Number of unique values in Y is {len(np.unique(Y, axis = 0))}. Truncation_e set to {truncation_e}")
 


    # Check format of quantiles_bandwidth
    if type(quantiles_bandwidth_X) != list:
        quantiles_bandwidth_X = [quantiles_bandwidth_X]

    if type(quantiles_bandwidth_Y) != list: 
        quantiles_bandwidth_Y = [quantiles_bandwidth_Y]

    
    # Arrays to stock test statistic for each value of bandwidth_X and bandwidth_Y
    test_stat_array = np.zeros((len(quantiles_bandwidth_X), len(quantiles_bandwidth_Y)))

    # Arrays to store outputs
    A_output = np.zeros((len(quantiles_bandwidth_X), len(quantiles_bandwidth_Y), X_test.shape[0], truncation_X))
    B_output = np.zeros((len(quantiles_bandwidth_X), len(quantiles_bandwidth_Y), X_test.shape[0], truncation_e))

    # Run test for each value of bandwidth_X and bandwidth_Y 
    i = 0
    for q_X in quantiles_bandwidth_X:
        j = 0
        for q_Y in quantiles_bandwidth_Y:
            # Compute gram matrics in this case
            K_X_train_train = compute_gram_matrix(X_train, X_train, kernel_X, q_X)  
            K_X_test_train = compute_gram_matrix(X_test, X_train, kernel_X, q_X)
            K_Y_train_train = compute_gram_matrix(Y_train, Y_train, kernel_Y, q_Y)
            K_Y_test_test = compute_gram_matrix(Y_test, Y_test, kernel_Y, q_Y)


            try:
                # Compute Test Stat and output projections
                test_stat, A, B = compute_test_statistic_from_gram_matrices(K_X_train_train, K_X_test_train, K_Y_train_train, K_Y_test_test, projection_X, truncation_X, truncation_e)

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


def compute_gram_matrix(
        X_1:np.array, X_2:np.array, kernel:str = 'gaussian', quantile_bandwidth:float = 0.5
        ) -> np.array:
    """ 
    Compute gram_matrix between X_1 and X_2 with respect to given kernel and quantile for bandwidth bandwidth.

    Args:
        - X_1 (np.array) : Matrix of obserervations
        - X_2 (np.array) : Matrix of obserervations
        - kernel (str) : Kernel function or name of kernel function. Options for name: 'gaussian', 'cosine', 'distance', 'laplace' 'student', 'gaussianZI', 'distanceZI', 'laplaceZI', 'studentZI'
        - quantile_bandwidth (float) : Quantile of distance matrix to use as quantile of bandwidth

    Returns:    
        - gram_matrix(np.array) : Gram matrix

    """

  
    # Compute number of oberservations and format input so also works for vectors
    n_1 = X_1.shape[0]
    n_2 = X_2.shape[0]
    X_1 = X_1.reshape(n_1, -1)   # so also works for X_1 input that are vectors
    X_2 = X_2.reshape(n_2, -1)   # so also works for X_2 input that are vectors
    
    # Compute distance matrix
    distance_matrix = (np.diag(X_1@X_1.T).reshape(n_1, 1) + np.diag(X_2@X_2.T).reshape(1, n_2) - 2*X_1@X_2.T)
    
    # Compute bandwidth from quantiles of distance matrix
    bandwidth = np.sqrt(np.quantile(distance_matrix[(distance_matrix > 0)], quantile_bandwidth))

    # Compute gram matrix
    if kernel == 'gaussian':
        gram_matrix = np.exp(-distance_matrix/(2*bandwidth**2))   

    if kernel == 'laplace':
        distance_matrix = np.zeros((n_1, n_2))
        for i in range(n_1):
            for j in range(n_2):
                distance_matrix[i,j] = np.sum(np.abs(X_1[i,:] - X_2[j,:]))
        gram_matrix = np.exp(-distance_matrix/bandwidth)

    if kernel == 'distance':
        gram_matrix = distance_matrix/bandwidth

    if kernel == 'student':
        gram_matrix = 1/(1 + distance_matrix/(bandwidth**2))


    if kernel == 'cosine':
        # using the same definition as in sparkX
        q1 = np.sqrt(np.quantile(X_1**2, axis = 0, q = quantile_bandwidth))
        q2 = np.sqrt(np.quantile(X_2**2, axis = 0, q = quantile_bandwidth))
        cos_X1 = np.cos(2*np.pi*X_1/q1)
        cos_X2 = np.cos(2*np.pi*X_2/q2)
        gram_matrix = cos_X1@cos_X2.T


    if kernel == 'linear':
        q1 = np.sqrt(np.quantile(X_1**2, axis = 0, q = quantile_bandwidth))
        q2 = np.sqrt(np.quantile(X_2**2, axis = 0, q = quantile_bandwidth))
        gram_matrix = (X_1/q1)@(X_2/q2).T


    if kernel == 'gaussianZI':
        prop_zero = ((X_1[np.sum(X_1**2, axis = 1) == 0]).shape[0] + (X_2[np.sum(X_2**2, axis = 1) == 0]).shape[0])/(X_1.shape[0] + X_2.shape[0])
        gram_matrix = np.exp(-distance_matrix/(2*bandwidth**2))*(1 - prop_zero)**2 + np.sqrt(2)*(prop_zero)*(1 - prop_zero)*(np.exp(-np.sum(X_2**2, axis = 1).reshape(1, -1)/(2*bandwidth**2)) + np.exp(-np.sum(X_1**2, axis = 1).reshape(-1, 1)/(2*bandwidth**2))) + np.sqrt(4*np.pi)*bandwidth*prop_zero**2

    if kernel == 'laplaceZI':
        prop_zero = ((X_1[np.sum(X_1**2, axis = 1) == 0]).shape[0] + (X_2[np.sum(X_2**2, axis = 1) == 0]).shape[0])/(X_1.shape[0] + X_2.shape[0])
        gram_matrix = (1/(2*bandwidth))*(1-prop_zero)**2*np.exp(-np.sqrt(distance_matrix)/bandwidth) + (prop_zero)*(1 - prop_zero)*(np.exp(-np.sum(np.sqrt(X_2**2), axis = 1).reshape(1, -1)/(bandwidth)) + np.exp(-np.sum(np.sqrt(X_1**2), axis = 1).reshape(-1, 1)/(bandwidth))) + 2*bandwidth*prop_zero**2

    if ['gaussian', 'distance', 'laplace', 'student', 'gaussianZI', 'laplaceZI', 'cosine', 'linear'].count(kernel) == 0:
        print('WARNING: kernel function uknown, using distance matrix.')
        gram_matrix = distance_matrix

    return gram_matrix



