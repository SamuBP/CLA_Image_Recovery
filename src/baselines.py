import numpy as np
from scipy.interpolate import griddata
from scipy.spatial import QhullError


def mean_fill(A, omega):
    """
    Fills the missing pixels with the mean intensity of the observed pixels.
    Only the entries of A where omega is True are read, the missing ones are never used.

    :param A: n x n NumPy array representing the image.
    :param omega: n x n boolean NumPy array, True where pixels are observed.
    :return: n x n NumPy array representing the reconstructed image.
    """
    # Mean intensity computed on the observed pixels only
    observed_mean = A[omega].mean()

    # Keep the observed pixels and replace the missing ones with the mean
    X = np.where(omega, A, observed_mean)

    return X


def interpolation_fill(A, omega):
    """
    Fills the missing pixels by 2D linear interpolation of the observed ones
    (using Delaunay triangulation). Pixels outside the convex hull of the
    observed points are filled using nearest-neighbor interpolation.
    If triangulation fails, nearest-neighbor interpolation is used for the full grid.
    
    :param A: n x n NumPy array representing the image.
    :param omega: n x n boolean NumPy array, True where pixels are observed.
    :return: n x n NumPy array representing the recostructed image.
    """
    # Extract (row, column) coordinates and intensities of the observed pixels
    points = np.argwhere(omega)
    values = A[omega]

    # Get the coordinates of every pixel of the image, where the interpolation is evaluated
    rows, cols = np.indices(A.shape)

    try:
        # Perform 2D linear interpolation where the observed points support triangulation
        X = griddata(points, values, (rows, cols), method="linear")

    except QhullError:
        # Use the nearest observed pixel when triangulation fails
        X = griddata(points, values, (rows, cols), method="nearest")

    else:
        # Fill pixels outside the convex hull using the nearest observed pixel
        outside = np.isnan(X)
        if outside.any():
            X_nearest = griddata(points, values, (rows, cols), method="nearest")
            X[outside] = X_nearest[outside]

    # Keep exactly the observed pixels (removes any rounding of the interpolant)
    X[omega] = A[omega]

    return X


def make_baseline(kind, A, omega):
    """
    Handling function: dispatches the reconstruction to the requested baseline.
    
    :param kind: kind of baseline: "mean" or "interpolation".
    :param A: n x n NumPy array representing the image.
    :param omega: n x n boolean NumPy array, True where pixels are observed.
    :return: n x n NumPy array representing the recostructed image.
    """
    # Ensure at least one pixel is selected
    if not omega.any():
        raise ValueError("Omega contains no observed pixels.")

    if kind == "mean":
        return mean_fill(A, omega)
    elif kind == "interpolation":
        return interpolation_fill(A, omega)
    else:
        raise ValueError("Unknown baseline kind.")
