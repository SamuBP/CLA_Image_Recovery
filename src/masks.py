import numpy as np

def random_mask(n, p, rng):
    """
    Generates an n x n boolean mask using independent Bernoulli sampling.

    :param n: Size of the square mask (n x n).
    :param p: Probability that each pixel is observed in (0, 1].
    :param rng: NumPy random generator used for reproducibility.
    :return: n x n boolean NumPy array, True where pixels are observed.
    """
    mask = rng.random((n, n)) < p
    return mask


def block_mask(n, p, rng, num_blocks):
    """
    Generates an n x n boolean mask with one or more random non-overlapping square blocks of missing pixels.

    :param n: Size of the square mask (n x n).
    :param p: Approximate fraction of observed pixels in (0, 1].
    :param rng: NumPy random generator used for reproducibility.
    :param num_blocks: Number of non-overlapping missing blocks.
    :return: n x n boolean NumPy array, True where pixels are observed.
    """
    # If all pixels are observed, return the mask without placing any missing blocks
    if p == 1.0:
        mask = np.ones((n, n), dtype=bool)
        return mask

    # The total missing area is (1 - p) * n^2, taking the square root gives each block's side length
    # Each block needs to be at least 1 pixel wide and to fit inside the matrix
    side = int(round(n * np.sqrt((1.0 - p) / num_blocks)))
    side = max(1, min(side, n))

    # Start with all pixels observed (True)
    mask = np.ones((n, n), dtype=bool)

    # Maximum number of block placements attempts to avoid infinite loops
    max_iter = 1000

    # Iterate to place each missing block
    for i in range(num_blocks):

        # Try random position, until a suitable spot is found
        for j in range(max_iter):

            # Compute a random top-left corner so the block fits inside the n x n matrix
            top = int(rng.integers(0, n - side + 1))
            left = int(rng.integers(0, n - side + 1))

            # Checks if all the pixels in the region are still observed, if True it updates them
            if mask[top : top+side, left : left+side].all():
                mask[top : top+side, left : left+side] = False
                break

        else:
            # Executed if the inner loop doesn't find a suitable spot
            raise ValueError("Could not place non-overlapping blocks.")

    return mask
    

def line_mask(n, p, rng, orientation="rows"):
    """
    Generates an n x n boolean mask where entire rows or columns are missing.

    :param n: Size of the square mask (n x n). 
    :param p: Approximate fraction of observed pixels in (0, 1).
    :param rng: NumPy random generator used for reproducibility.
    :param orientation: "rows" to remove whole rows, "columns" to remove whole columns.
    :return: n x n boolean NumPy array, True where pixels are observed.
    """
    # Compute how many full lines to remove
    num_remove = int(round((1.0 - p) * n))
    
    # Pick the indices of the lines to remove at random, without replacement
    missing_lines = rng.choice(n, size=num_remove, replace=False)

    # Start with all pixels observed (True)
    mask = np.ones((n, n), dtype=bool) 

    # Set the selected rows or columns to False
    if orientation == "rows":
        mask[missing_lines, :] = False
    elif orientation == "columns":
        mask[:, missing_lines] = False
    else:
        raise ValueError("Orientation must be 'rows' or 'columns'.")

    return mask


def biased_mask(n, p, rng, strength):
    """
    Generates an n x n boolean mask with spatially biased sampling, where
    pixels near the center are more likely to be observed than border pixels.

    :param n: Size of the square mask (n x n). 
    :param p: Approximate fraction of observed pixels in (0, 1).
    :param rng: NumPy random generator used for reproducibility.   
    :param strength: Non-negative bias strength towards the center.
    :return: n x n boolean NumPy array, True where pixels are observed. 
    """
    # Number of pixels to observe
    num_observed = int(round(p * n * n))

    # Coordinate of the matrix center
    center = (n - 1) / 2.0

    # Build row and column index grids and normalize coordinates to [-1, 1]
    rows, cols = np.indices((n, n))
    norm_rows = (rows - center) / center
    norm_cols = (cols - center) / center

    # Compute the square distance of each pixel from the center (0 at center, 2 at corners)
    squared_distance = norm_rows ** 2 + norm_cols ** 2

    # Compute Gaussian weights decaying from the center to the borders
    # and flatten the 2D grid in 1D for rng.choice
    weights = np.exp(-strength * squared_distance).ravel()

    # Normalize weights in a probability distribution, which sums up to 1
    probabilities = weights / weights.sum()

    # Draw num_observed distinct flat indices without replacement,
    # weighted by probabilities so central pixels are more likely to be selected
    observed_indices = rng.choice(n * n, size=num_observed, replace=False, p=probabilities)

    # Start with a 1D mask of all missing pixels (False)
    mask = np.zeros(n * n, dtype=bool) 

    # Mark sampled pixels as observed (True) and reshape back to n x n
    mask[observed_indices] = True
    mask = mask.reshape(n, n)

    return mask


def make_mask(kind, n, p, rng, num_blocks=1, strength=3.0):
    """
    Handling function: dispatches mask generation to the requested mask function.
    
    :param kind: Kind of mask between "random", "block", "rows", "columns" or "biased".
    :param n: Size of the square mask (n x n).
    :param p: Probability that each pixel is observed in (0, 1].
    :param rng: NumPy random generator used for reproducibility.
    :param num_blocks: Number of missing blocks, only for kind="block".
    :param strength: Bias towards the center, only for kind="biased".
    :return: boolean NumPy array of size n x n, True where the pixel is observed.    
    """
    if not (0.0 < p <= 1.0):
        raise ValueError("p must be in (0, 1].")

    if kind == "random":
        return random_mask(n, p, rng)
    elif kind == "block":
        return block_mask(n, p, rng, num_blocks)
    elif kind == "rows":
        return line_mask(n, p, rng, "rows")
    elif kind == "columns":
        return line_mask(n, p, rng, "columns")
    elif kind == "biased":
        return biased_mask(n, p, rng, strength)
    else:
        raise ValueError("Unknown mask kind.")


def split_mask(omega, val_frac, rng):
    """
    Splits an observed mask omega into two disjoint boolean masks: omega_train and omega_val.

    :param omega: n x n boolean NumPy array, True where pixels are observed.
    :param val_frac: Fraction of observed pixels assigned to the held-out validation set in (0, 1).
    :param rng: NumPy random generator used for reproducibility.
    :return: tuple (omega_train, omega_val), both n x n boolean NumPy arrays.
    """
    if not (0.0 < val_frac < 1.0):
        raise ValueError("val_frac must be in (0, 1).")

    # Flat indices of all observed pixels in omega
    observed_indices = np.flatnonzero(omega)
    num_observed = len(observed_indices)

    # At least one pixel for each set is needed
    if num_observed < 2:
        raise ValueError("omega needs at least 2 observed pixels to be split.")

    # Number of observed pixels to hold out for validation (at least 1, at most num_observed - 1)
    num_val = int(round(val_frac * num_observed))
    num_val = max(1, min(num_val, num_observed - 1))

    # Randomly select validation indices among the observed ones without replacement
    val_indices = rng.choice(observed_indices, size=num_val, replace=False)

    # Build the held-out validation mask
    omega_val = np.zeros(omega.size, dtype=bool)
    omega_val[val_indices] = True
    omega_val = omega_val.reshape(omega.shape)

    # Assign all remaining observed pixels to the training mask
    omega_train = omega & ~omega_val

    return omega_train, omega_val
