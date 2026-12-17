import numpy as np
from src.metrics import masked_relative_error

def solve_factor(A, omega, F, lam):
    """
    Updates one low-rank factor while keeping the other fixed. For each row of A,
    it solves a small regularized least-squares problem using only the observed pixels
    of that row, ensuring that missing entries are never read. To update the other
    factor, call this function on A.T and omega.T
    
    :param A: n x n NumPy array representing the image.
    :param omega: n x n boolean NumPy array, True where pixels are observed.
    :param F: n x r NumPy array representing the fixed factor.
    :param lam: Positive Tikhonov regularization parameter. Guarantees that every row's linear system is invertible.
    :return: n x r NumPy array representing the updated factor
    """
    # Extract the image side length n and the target rank r
    n = A.shape[0]
    r = F.shape[1]

    # Build the regularization matrix. It guarantees invertibility even for few observed pixels in a row
    reg = lam * np.eye(r)

    # Pre-allocate the updated factor matrix of size n x r
    new_factor = np.zeros((n, r))

    # Solve n independent ridge regression problems (one per row)
    for i in range(n):

        # Boolean mask of the columns observed in row i
        observed = omega[i]

        # Extract the rows of F corresponding to the observed pixels
        F_obs = F[observed]

        # Extract the observed pixel intensities in row i
        a_obs = A[i, observed]

        # Compute the Gram matrix (r x r)
        gram = F_obs.T @ F_obs

        # Build the left-hand side matrix of the normal equations
        lhs = gram + reg

        # Build the right-hand side vector of the normal equations
        rhs = F_obs.T @ a_obs

        # Solve the linear system for the optimal row u_i
        new_factor[i] = np.linalg.solve(lhs, rhs)

    return new_factor


def als(A, omega, rank, lam=1e-3, max_iter=300, tol=1e-4, tol_change=1e-7, init="svd",
        rng=None, iteration_callback=None):
    """
    Reconstructs the missing pixels of an image using Alternating Least Squares (ALS),
    approximating the image as the product of two low-rank factors without ever reading
    the missing entries of A. Starting from an initial factor estimate, the algorithm
    alternates regularized least-squares updates for each factor until the observed
    residual falls below tol, stops decreasing significantly, or max_iter is reached.
    
    :param A: n x n NumPy array representing the image.
    :param omega: n x n boolean NumPy array, True where pixels are observed.
    :param rank: Target rank of the low-rank reconstruction.
    :param lam: Positive Tikhonov regularization parameter. Guarantees that every row's linear system is invertible.
    :param max_iter: Maximum number of iterations. Must be at least 1.
    :param tol: Stopping tolerance on the relative residual on the observed pixels.
    :param tol_change: Stopping tolerance on the change in residual between consecutive iterations.
    :param init: Initialization strategy: "svd" or "random".
    :param rng: NumPy random generator for reproducibility.
    :param iteration_callback: Optional function called with the reconstruction after each iteration.
    :return: tuple (X, history), where X is the n x n reconstructed image and history is a dictionary
             with the 'residual' and the string 'stop_reason' ("converged", "stagnated" or "max_iter").
    """
    # Require at least one iteration to compute a reconstruction
    if max_iter < 1:
        raise ValueError("max_iter must be at least 1.")

    # Extract image side length n
    n = A.shape[0]

    # Ensure the regularization parameter is strictly positive so every subproblem is solvable
    if lam <= 0:
        raise ValueError("lam must be positive.")

    # The target rank must be a valid number of columns for the factors
    if not 1 <= rank <= n:
        raise ValueError("Rank must be between 1 and n.")

    # Without observed pixels the algorithm cannot start
    if not omega.any():
        raise ValueError("Omega contains no observed pixels.")

    # Reject all-zero observations because the relative residual is undefined
    if not np.any(A[omega] != 0.0):
        raise ValueError("All observed pixels are zero.")

    # SVD initialization from the rescaled zero-filled image
    if init == "svd":

        # Compute the fraction of observed pixels p
        p = omega.mean()

        # Zero-fill missing pixels, rescale by 1/p to obtain an unbiased estimate of A, 
        # then compute the thin SVD of the rough estimate
        A_est = np.where(omega, A, 0.0) / p
        _, s, Vt = np.linalg.svd(A_est, full_matrices=False)

        # Build the initial n x rank factor V from the top rank singular components
        V = Vt[:rank].T * np.sqrt(s[:rank])

    # Random Gaussian initialization
    elif init == "random":

        # A seeded generator is required, otherwise the run cannot be reproduced
        if rng is None:
            raise ValueError("init='random' requires a seeded rng.")
        
        # Draw entries from a standard normal distribution, scaled by 1/sqrt(rank) to keep norms bounded
        V = rng.standard_normal((n, rank)) / np.sqrt(rank)

    # Raise an error if an unsupported initialization strategy is requested
    else:
        raise ValueError("Unknown initialization.")

    # Initialize dictionary to record residual at each iteration
    history = {"residual": []}

    # Track the residual from the previous iteration to detect convergence stagnation
    previous_residual = np.inf

    # Reason why the iteration ended
    stop_reason = "max_iter"

    # Main ALS loop
    for k in range(max_iter):

        # Alternate least-squares updates: first solve for U with V fixed, then for V with U fixed
        U = solve_factor(A, omega, V, lam)
        V = solve_factor(A.T, omega.T, U, lam)

        # Reconstruct the current rank-r image estimate from the two factors
        X = U @ V.T

        # Compute and record the relative residual on observed pixels
        residual = masked_relative_error(A, X, omega)
        history["residual"].append(residual)

        # Report the current reconstruction for optional diagnostics
        if iteration_callback is not None:
            iteration_callback(X)

        # Stop if the observed residual is below the threshold
        if residual < tol:
            stop_reason = "converged"
            break

        # Stop if the residual stopped decreasing significantly (plateau)
        if abs(previous_residual - residual) < tol_change:
            stop_reason = "stagnated"
            break

        # Store the current residual for the next iteration's stagnation check
        previous_residual = residual

    # Record how the iteration ended
    history["stop_reason"] = stop_reason

    return X, history
