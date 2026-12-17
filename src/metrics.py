import numpy as np

def masked_relative_error(A, X, region):
    """
    Computes the relative Frobenius error between A and X restricted to the pixels selected by region
    
    :param A: n x n NumPy array representing the complete image.
    :param X: n x n NumPy array representing the reconstructed image.
    :param region: n x n boolean NumPy array, True where the error is measured.
    :return: relative error on the selected pixels.
    """
    # Ensure at least one pixel is selected
    if not region.any():
        raise ValueError("The region contains no pixels.")

    # Compute the Euclidean norm of the reconstruction error on the selected pixels
    error_norm = np.linalg.norm((A - X)[region])

    # Compute the Euclidean norm of the true image on the same pixels
    true_norm = np.linalg.norm(A[region])

    # Normalize the absolute error by the true signal norm to get a relative error
    relerr = error_norm / true_norm

    return relerr


def evaluate_relative_error(A, X, region):
    """
    Computes the masked relative error and reports whether it is defined.

    :param A: n x n NumPy array representing the reference image.
    :param X: n x n NumPy array representing the reconstructed image.
    :param region: n x n boolean NumPy array, True where the error is measured.
    :return: tuple (relerr, status), with relerr set to None when the error is undefined.
    """
    # Report when the region contains no pixels to evaluate
    if not region.any():
        return None, "empty_region"

    # Check whether the reference norm can be used to normalize the error
    true_norm = np.linalg.norm(A[region])
    if true_norm == 0.0:
        return None, "zero_reference_norm"

    # Compute the relative error on the selected pixels
    relerr = masked_relative_error(A, X, region)

    return relerr, "defined"


def evaluate_reconstruction(A_clean, A_observed, X, acquired, train, validation):
    """
    Evaluates a final reconstruction by comparing it with the acquired values on
    the training and validation pixels, and with the clean image on the missing
    pixels and across the full image.

    :param A_clean: n x n NumPy array representing the clean reference image.
    :param A_observed: n x n NumPy array containing the acquired values, possibly noisy.
    :param X: n x n NumPy array representing the raw reconstruction.
    :param acquired: n x n boolean NumPy array, True where a pixel was acquired.
    :param train: n x n boolean NumPy array, True where a pixel was used for fitting.
    :param validation: n x n boolean NumPy array, True where a pixel was held out for selection.
    :return: dictionary containing the four errors and their reporting statuses.
    """
    # Evaluate fit against the acquired values
    train_residual, train_status = evaluate_relative_error(A_observed, X, train)

    # Evaluate validation against the acquired values
    validation_error, validation_status = evaluate_relative_error(A_observed, X, validation)

    # Evaluate recovery on pixels missing from the original acquisition
    test = ~acquired
    test_error, test_status = evaluate_relative_error(A_clean, X, test)

    # Evaluate the full reconstruction against the clean image
    full_region = np.ones_like(acquired, dtype=bool)
    global_error, global_status = evaluate_relative_error(A_clean, X, full_region)

    # Collect the final errors and their reporting statuses
    metrics = {
        "train_residual": train_residual,
        "train_status": train_status,
        "validation_error": validation_error,
        "validation_status": validation_status,
        "test_error": test_error,
        "test_status": test_status,
        "global_error": global_error,
        "global_status": global_status,
    }

    return metrics
