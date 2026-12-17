import matplotlib.pyplot as plt
import numpy as np


# Use the same colors and labels for each reconstruction method
METHOD_COLORS = {
    "mean": "#7F7F7F",
    "interpolation": "#1F77B4",
    "als": "#FF7F0E",
}

METHOD_NAMES = {
    "mean": "Mean filling",
    "interpolation": "Local interpolation",
    "als": "ALS",
}

# Set the colors for the visual image categories
CATEGORY_COLORS = {
    "smooth": "#1F77B4",
    "structured": "#FF7F0E",
    "textured": "#2CA02C",
}

# Use readable labels for the images in the catalog
IMAGE_NAMES = {
    "smooth_green_hill": "Green Hill",
    "smooth_mount_fuji": "Mount Fuji",
    "smooth_surfer_beach": "Surfer on the Beach",
    "structured_aloe_vera": "Aloe Vera",
    "structured_orange_tree": "Orange Tree",
    "structured_soybeans": "Soybeans",
    "textured_desert": "Desert",
    "textured_water_bubbles": "Water Bubbles",
    "textured_wood_bark": "Wood Bark",
}

# Set the common figure style
FIGURE_TITLE_SIZE = 14
SUBPLOT_TITLE_SIZE = 11
LEGEND_SIZE = 10
GRID_ALPHA = 0.2
MISSING_PIXEL_COLOR = "#D62828"


def show_image(ax, image, observed_mask=None, *, interpolation=None):
    """
    Displays a grayscale image on a fixed intensity scale.

    :param ax: Matplotlib axis on which to display the image.
    :param image: Two-dimensional array of image intensities.
    :param observed_mask: Optional Boolean mask with True for observed pixels.
    :param interpolation: Optional Matplotlib interpolation mode.
    :return: Matplotlib image artist.
    """
    # Clip only the values used for display
    displayed_image = np.clip(image, 0.0, 1.0)
    grayscale = plt.get_cmap("gray")

    # Show pixels outside the observation mask in red
    if observed_mask is not None:
        displayed_image = np.ma.masked_where(~observed_mask, displayed_image)
        grayscale = grayscale.with_extremes(bad=MISSING_PIXEL_COLOR)

    return ax.imshow(
        displayed_image, cmap=grayscale, vmin=0.0, vmax=1.0, interpolation=interpolation
    )
