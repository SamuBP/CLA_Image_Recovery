from pathlib import Path
from time import perf_counter

import numpy as np

from src.images import load_gray_square
from src.masks import make_mask, split_mask
from src.baselines import make_baseline
from src.metrics import evaluate_relative_error, evaluate_reconstruction
from src.als import als


VALIDATION_FRACTION = 0.10


def prepare_experiment(config):
    """
    Prepares the shared data for a single image recovery experiment.
    Loads the clean image, generates and splits the acquisition mask, and adds
    Gaussian noise to the acquired pixels using separate random generators.

    :param config: Dictionary containing the following fields:
        image_path: Path to the input JPG, as a string or Path.
        n: Positive integer side length of the preprocessed square image.
        mask_kind: One of "random", "block", "rows", "columns", or "biased".
        p_requested: Requested fraction of observed pixels in (0, 1].
        sigma: Gaussian noise standard deviation on the normalized intensity scale.
        mask_seed: Integer seed used to generate the acquisition mask.
        split_seed: Integer seed used to select the validation pixels.
        noise_seed: Integer seed used to generate the Gaussian noise.
        mask_options: Optional dictionary with num_blocks for "block" or strength for "biased".
    :return: Dictionary containing the following fields:
        A_clean: n x n float64 NumPy array containing the clean reference image.
        A_observed: n x n float64 NumPy array containing the acquired values, including
            noise, with NaN outside the acquisition mask.
        A_train: n x n float64 NumPy array containing the training values, with zeros
            outside the training mask.
        acquired: n x n boolean NumPy array, True where a pixel was acquired.
        train: n x n boolean NumPy array, True where a pixel is used for fitting.
        validation: n x n boolean NumPy array, True where an acquired pixel is held out for validation.
        metadata: Dictionary containing configuration, realized coverage, and preparation diagnostics.
    """
    setup_start = perf_counter()

    # Read the image path and derive the catalog ID from the filename
    image_path = Path(config["image_path"])
    image_id = image_path.stem
    image_path_text = str(image_path)

    # Read the target side length used by the image preprocessing function
    n = config["n"]

    # Read the acquisition geometry and the fraction requested from its generator
    mask_kind = config["mask_kind"]
    p_requested = config["p_requested"]

    # Read the options supplied for the selected geometry
    mask_options = dict(config.get("mask_options", {}))

    # Read and validate the noise level on the normalized intensity scale
    sigma = config["sigma"]
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("Sigma must be finite and non-negative.")

    # Read the seeds for the three independent random streams
    mask_seed = config["mask_seed"]
    split_seed = config["split_seed"]
    noise_seed = config["noise_seed"]

    # Load the clean image used as the reference for recovery
    A_clean = load_gray_square(image_path, n)

    # Generate the acquisition mask using the configured geometry and seed
    mask_rng = np.random.default_rng(mask_seed)
    acquired = make_mask(mask_kind, n, p_requested, mask_rng, **mask_options)

    # Reserve the approved fraction of acquired pixels for validation
    split_rng = np.random.default_rng(split_seed)
    train, validation = split_mask(acquired, VALIDATION_FRACTION, split_rng)

    # Generate one noise value for each acquired pixel
    noise_rng = np.random.default_rng(noise_seed)
    num_acquired = np.count_nonzero(acquired)
    noise = noise_rng.normal(0.0, sigma, size=num_acquired)

    # Store acquired intensities with their raw perturbations
    A_observed = np.full_like(A_clean, np.nan)
    A_observed[acquired] = A_clean[acquired] + noise

    # Expose only training values at the solver boundary
    A_train = np.where(train, A_observed, 0.0)

    # Measure realized coverage before and after the validation split
    p_acq = acquired.mean()
    p_train = train.mean()

    # Count the rows and columns with no observed pixels
    acquired_empty_rows = np.count_nonzero(~acquired.any(axis=1))
    acquired_empty_columns = np.count_nonzero(~acquired.any(axis=0))

    # Count rows and columns without any training observations
    train_empty_rows = np.count_nonzero(~train.any(axis=1))
    train_empty_columns = np.count_nonzero(~train.any(axis=0))

    # Measure the preparation time before any candidate is run
    setup_seconds = perf_counter() - setup_start

    # Collect the configuration, realized coverage, and preparation diagnostics
    metadata = {
        "image_id": image_id,
        "image_path": image_path_text,
        "n": n,
        "mask_kind": mask_kind,
        "mask_options": mask_options,
        "p_requested": p_requested,
        "p_acq": p_acq,
        "p_train": p_train,
        "sigma": sigma,
        "mask_seed": mask_seed,
        "split_seed": split_seed,
        "noise_seed": noise_seed,
        "acquired_empty_rows": acquired_empty_rows,
        "acquired_empty_columns": acquired_empty_columns,
        "train_empty_rows": train_empty_rows,
        "train_empty_columns": train_empty_columns,
        "setup_seconds": setup_seconds,
    }

    # Collect the shared data and metadata for subsequent candidate runs
    experiment = {
        "A_clean": A_clean,
        "A_observed": A_observed,
        "A_train": A_train,
        "acquired": acquired,
        "train": train,
        "validation": validation,
        "metadata": metadata,
    }

    return experiment


def run_candidate(experiment, method, parameters, init_seed=None, track_validation_history=False):
    """
    Fits one method on the prepared training observations and evaluates the raw
    reconstruction on the acquired pixels held out for validation.

    :param experiment: Dictionary returned by prepare_experiment.
    :param method: One of "mean", "interpolation", or "als".
    :param parameters: Dictionary containing the arguments for the selected method:
        mean, interpolation: Empty dictionary.
        als: Required rank and optional lam, max_iter, tol, tol_change, and init.
        Omitted arguments use the solver defaults. The runner manages rng and
        iteration_callback through init_seed and track_validation_history.
    :param init_seed: Integer seed required when ALS uses random initialization.
    :param track_validation_history: If True, records the validation error at each ALS iteration.
    :return: Dictionary containing the following fields:
        method: Method name.
        parameters: Copy of the supplied method arguments.
        init_seed: Random ALS initialization seed, or None when unused.
        X: Raw n x n NumPy array containing the reconstruction.
        history: Solver history dictionary, or None for a baseline.
        fit_seconds: Elapsed time in seconds for the method call.
        iterations: Number of recorded solver iterations, or None for a baseline.
        stop_reason: Solver stop reason, or None for a baseline.
        als_target_rank: Requested ALS rank, or None for other methods.
        validation_error: Relative error on validation, or None when undefined.
        validation_status: Reporting status returned by evaluate_relative_error.
    """
    # Read the matrix and mask shared by all methods during fitting
    A_train = experiment["A_train"]
    train = experiment["train"]

    # Keep a copy of the supplied settings for the result dictionary
    candidate_parameters = dict(parameters)

    # Keep runtime arguments separate from the settings recorded in the result
    solver_options = candidate_parameters.copy()

    # Reserve the random generator for the runner and keep held-out tracking outside the fit
    managed_options = {"rng", "iteration_callback"}
    invalid_options = managed_options.intersection(solver_options)
    if invalid_options:
        option_names = ", ".join(sorted(invalid_options))
        raise ValueError(f"Unsupported candidate options: {option_names}.")

    # Identify whether the candidate requires a random initialization
    random_init = method == "als" and solver_options.get("init") == "random"

    # Use a separate seeded generator for random ALS initialization
    if random_init:
        if init_seed is None:
            raise ValueError("Random ALS initialization requires init_seed.")
        solver_options["rng"] = np.random.default_rng(init_seed)

    # Reject an initialization seed when the method does not use it
    elif init_seed is not None:
        raise ValueError("init_seed is only used for random ALS initialization.")

    if method == "als":

        # Set up per-iteration validation only when requested
        if track_validation_history:

            # Store one validation error for each completed ALS iteration
            validation_history = []

            # Read the acquired values and the mask reserved for validation
            A_observed = experiment["A_observed"]
            validation = experiment["validation"]

            def record_validation(X_current):
                """
                Computes the relative error on the held-out acquired pixels
                and appends it to the validation history for this fit.

                :param X_current: n x n NumPy array containing the raw
                    reconstruction after the current ALS iteration.
                :return: None.
                """
                # Compare the reconstruction with the held-out acquired pixels
                error, _ = evaluate_relative_error(A_observed, X_current, validation)

                # Keep the scores in the same order as the training residuals
                validation_history.append(error)

            # Pass the scoring function to ALS as a runtime option
            solver_options["iteration_callback"] = record_validation

        # Time the ALS fit including initialization inside the solver
        fit_start = perf_counter()
        X, history = als(A_train, train, **solver_options)
        fit_seconds = perf_counter() - fit_start

        # Add the validation scores to the history returned by the solver
        if track_validation_history:
            history["validation_error"] = validation_history

    elif method in ("mean", "interpolation"):
        # Check that the selected baseline has no solver arguments
        if solver_options:
            raise ValueError(f"{method} does not accept solver parameters.")

        # Time the baseline reconstruction
        fit_start = perf_counter()
        X = make_baseline(method, A_train, train)
        fit_seconds = perf_counter() - fit_start

        # Baselines return a reconstruction without an iteration history
        history = None

    else:
        raise ValueError(f"Unknown method: {method!r}.")

    # Set unavailable diagnostics for methods where they do not apply
    iterations = None
    stop_reason = None
    als_target_rank = None

    # Read the iteration count and stopping reason from the solver history
    if history is not None:
        iterations = len(history["residual"])
        stop_reason = history["stop_reason"]

    # Record the ALS target rank
    if method == "als":
        als_target_rank = candidate_parameters["rank"]

    # Read the acquired values and the region reserved for validation
    A_observed = experiment["A_observed"]
    validation = experiment["validation"]

    # Score the raw reconstruction on validation after measuring fit time
    validation_error, validation_status = evaluate_relative_error(A_observed, X, validation)

    # Collect the reconstruction, execution diagnostics, and validation score
    candidate = {
        "method": method,
        "parameters": candidate_parameters,
        "init_seed": init_seed,
        "X": X,
        "history": history,
        "fit_seconds": fit_seconds,
        "iterations": iterations,
        "stop_reason": stop_reason,
        "als_target_rank": als_target_rank,
        "validation_error": validation_error,
        "validation_status": validation_status,
    }

    return candidate


def summarize_result(experiment, candidate):
    """
    Summarizes one completed candidate by combining the experiment metadata,
    fit diagnostics, and final reconstruction errors.

    :param experiment: Dictionary returned by prepare_experiment.
    :param candidate: Dictionary returned by run_candidate for the same experiment.
    :return: Flat dictionary containing the following fields:
        metadata: Prepared experiment metadata from prepare_experiment, expanded
            into individual entries in the result.
        method: Name of the recovery method.
        parameters: Dictionary of arguments supplied to the method.
        init_seed: Seed for random ALS initialization, or None when unused.
        fit_seconds: Time in seconds spent inside the method call.
        iterations: Number of solver iterations, or None for a baseline.
        stop_reason: Reason the solver stopped, or None for a baseline.
        als_target_rank: Rank requested for ALS, or None for other methods.
        metrics: Final reconstruction errors and reporting statuses from
            evaluate_reconstruction, expanded into individual entries in the result.
    """
    # Read the clean reference and the acquired values used for evaluation
    A_clean = experiment["A_clean"]
    A_observed = experiment["A_observed"]

    # Read the masks that define the evaluation regions
    acquired = experiment["acquired"]
    train = experiment["train"]
    validation = experiment["validation"]

    # Reuse the raw reconstruction from the completed fit
    X = candidate["X"]

    # Evaluate the reconstruction, including the originally missing pixels
    metrics = evaluate_reconstruction(A_clean, A_observed, X, acquired, train, validation)

    # Copy the configuration dictionaries for the result row
    metadata = experiment["metadata"].copy()
    metadata["mask_options"] = metadata["mask_options"].copy()
    parameters = candidate["parameters"].copy()

    # Collect the experiment metadata, fit diagnostics, and final metrics
    result = {
        **metadata,
        "method": candidate["method"],
        "parameters": parameters,
        "init_seed": candidate["init_seed"],
        "fit_seconds": candidate["fit_seconds"],
        "iterations": candidate["iterations"],
        "stop_reason": candidate["stop_reason"],
        "als_target_rank": candidate["als_target_rank"],
        **metrics,
    }

    return result
