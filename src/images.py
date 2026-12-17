import numpy as np
from PIL import Image

def load_gray_square(path, n):
    """
    Loads an image, converts it to grayscale if needed, center-crops it to a square, 
    resizes it to n x n, and normalizes pixel intensities to [0, 1].

    :param path: Path to the image file.
    :param n: Target size length in pixels for the output square matrix.
    :return: float64 NumPy array of size n x n with grayscale values in [0,1].
    """
    # Open the image file from the given path
    image = Image.open(path)

    # Convert to grayscale ("L") if the image is not already in that mode
    if image.mode != "L":
        image = image.convert("L")

    # Get the image dimensions in pixels (width and height)
    width, height = image.size

    # Use the shorter side as the square size to avoid distorting aspect ratio
    crop_size = min(width, height)

    # Compute the top-left corner offsets to center the crop
    top = (height - crop_size) // 2
    left = (width - crop_size) // 2

    # Extract the central square box of size crop_size x crop_size
    cropped_image = image.crop((left, top, left + crop_size, top + crop_size))

    # Resize the cropped square to n x n using Lanczos resampling to minimize artifacts
    resized_image = cropped_image.resize((n, n), Image.LANCZOS)

    # Convert pixels [0, 255] to float64 for numerical precision
    # and normalize grayscale intensities to [0, 1]
    pixel_matrix = np.asarray(resized_image, dtype=np.float64) / 255.0

    # Ensure all pixel intensities strictly lie within [0, 1]
    normalized_matrix = np.clip(pixel_matrix, 0.0, 1.0)

    return normalized_matrix


def spectrum_oracle(A):
    """
    Computes the singular values of A and, for every k = 1, ..., n, the relative
    Frobenius error of the best rank-k approximation of A (Eckart-Young theorem):
    ||A - A_k||_F / ||A||_F = sqrt(sum_{i>k} s_i^2 / sum_i s_i^2).

    :param A: n x n NumPy array representing the complete image.
    :return: tuple (s, oracle_relerr), both NumPy arrays: s are the singular values, 
    oracle_relerr the relative error of the best rank-k approximation.
    """
    # Compute only singolar values, sorted decreasingly
    s = np.linalg.svd(A, compute_uv=False)

    # Squared singular values, their sum is ||A||_F^2
    s_squared = s ** 2

    # Sum squared singular values from smallest to largest.
    # After reversing back, entry i holds sum_{j >= i} s_j^2
    tail_energy = np.cumsum(s_squared[::-1])[::-1]

    # Shift left by 1 so entry k-1 holds the discarded energy sum_{j > k} s_j^2
    # We append 0 for full rank (k = n)
    tail_energy = np.append(tail_energy[1:], 0.0)

    # Relative error of the best rank-k approximation (Frobenius error)
    oracle_relerr = np.sqrt(np.maximum(0.0, tail_energy / np.sum(s_squared)))

    return s, oracle_relerr


def energy_rank(s, threshold):
    """
    Computes the smallest rank k that captures at least threshold fraction
    of the total Frobenius energy.

    :param s: NumPy array of singular values in decreasing order.
    :param threshold: Target energy fraction in (0, 1].
    :return: Smallest integer rank needed to reach the energy threshold.
    """
    if not (0.0 < threshold <= 1.0):
        raise ValueError("Threshold must be in (0, 1].")

    # Build a sorted array in (0, 1] where entry k-1 is the fraction of total energy
    # retained by keeping only the first k singular values
    s_squared = s ** 2
    cum_energy = np.cumsum(s_squared) / np.sum(s_squared)

    # Find the first index reaching the threshold and 
    # convert it to a 1-based rank to guard against rounding (threshold = 1.0)
    idx = int(np.searchsorted(cum_energy, threshold))
    rank = min(idx + 1, len(s))

    return rank