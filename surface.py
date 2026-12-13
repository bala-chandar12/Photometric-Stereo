import cv2
import numpy as np
import os


# ============================================================
# CONFIGURATION
# ============================================================

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
IMAGE_DIR = BASE_DIR / "images"

INPUT_RIGHT  = str(IMAGE_DIR / "right.bmp")
INPUT_BOTTOM = str(IMAGE_DIR / "bottom.bmp")
INPUT_LEFT   = str(IMAGE_DIR / "left.bmp")
INPUT_TOP    = str(IMAGE_DIR / "top.bmp")

OUTPUT_FILE = str(BASE_DIR / "surfacefx_like.png")

# SurfaceFX-like parameters
SIGMA = 1

# Gray background
BRIGHTNESS = 128

# Controls how strongly curvature is displayed
CONTRAST = 90

# Percentile clipping removes extreme outliers
LOW_PERCENTILE = 1.0
HIGH_PERCENTILE = 99.0

# Change to -1 if bright/dark curvature is reversed
CURVATURE_SIGN = 1.0


# ============================================================
# LOAD IMAGE
# ============================================================

def load_gray(path):

    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        raise FileNotFoundError(path)

    return img.astype(np.float32)


# ============================================================
# NORMALIZE FOUR LIGHT IMAGES
# ============================================================

def normalize_images(images):

    """
    Normalize global illumination differences between
    Right / Bottom / Left / Top images.

    Each image is scaled according to its robust median.
    """

    medians = []

    for img in images:

        # Ignore very dark pixels
        valid = img[img > np.percentile(img, 10)]

        median = np.median(valid)

        medians.append(median)

    reference = np.mean(medians)

    normalized = []

    for img, median in zip(images, medians):

        gain = reference / (median + 1e-6)

        img_norm = img * gain

        normalized.append(img_norm)

    return normalized


# ============================================================
# PHOTOMETRIC STEREO
# ============================================================

def photometric_stereo(images):

    """
    Images MUST be:

        0 = Right
        1 = Bottom
        2 = Left
        3 = Top

    Light vectors are approximately 45-degree directional
    lights with a frontal component.
    """

    right, bottom, left, top = images

    # --------------------------------------------------------
    # Light directions
    #
    # Coordinate:
    #       X -> right
    #       Y -> down
    #       Z -> camera
    #
    # --------------------------------------------------------

    L = np.array([
        [ 1.0,  0.0, 1.0],   # Right
        [ 0.0,  1.0, 1.0],   # Bottom
        [-1.0,  0.0, 1.0],   # Left
        [ 0.0, -1.0, 1.0],   # Top
    ], dtype=np.float32)

    # Normalize light vectors
    L /= np.linalg.norm(L, axis=1, keepdims=True)

    h, w = right.shape

    # --------------------------------------------------------
    # Construct intensity matrix
    # --------------------------------------------------------

    I = np.stack(
        [right, bottom, left, top],
        axis=0
    )

    I = I.reshape(4, -1)

    # --------------------------------------------------------
    # Solve:
    #
    # I = L G
    #
    # G = rho * N
    #
    # --------------------------------------------------------

    L_pinv = np.linalg.pinv(L)

    G = L_pinv @ I

    G = G.reshape(3, h, w)

    # --------------------------------------------------------
    # Albedo
    # --------------------------------------------------------

    albedo = np.linalg.norm(G, axis=0)

    # --------------------------------------------------------
    # Surface normals
    # --------------------------------------------------------

    normals = G / (albedo[None, :, :] + 1e-8)

    Nx = normals[0]
    Ny = normals[1]
    Nz = normals[2]

    return Nx, Ny, Nz, albedo


# ============================================================
# NORMALS -> SURFACE GRADIENTS
# ============================================================

def normals_to_gradients(Nx, Ny, Nz):

    """
    For a surface:

        p = dz/dx = -Nx/Nz
        q = dz/dy = -Ny/Nz
    """

    Nz_safe = np.where(
        np.abs(Nz) < 0.05,
        0.05,
        Nz
    )

    p = -Nx / Nz_safe
    q = -Ny / Nz_safe

    # Remove extreme unstable values
    p = np.clip(p, -10, 10)
    q = np.clip(q, -10, 10)

    return p, q


# ============================================================
# CURVATURE
# ============================================================

def calculate_curvature(p, q, sigma=1.5):

    """
    SurfaceFX-like curvature approximation.

    For shallow surfaces:

        curvature ≈ d(p)/dx + d(q)/dy

    which is approximately:

        Laplacian(z)
    """

    # --------------------------------------------------------
    # Smooth gradients
    # --------------------------------------------------------

    p_smooth = cv2.GaussianBlur(
        p.astype(np.float32),
        (0, 0),
        sigma
    )

    q_smooth = cv2.GaussianBlur(
        q.astype(np.float32),
        (0, 0),
        sigma
    )

    # --------------------------------------------------------
    # Derivatives
    # --------------------------------------------------------

    dp_dx = cv2.Sobel(
        p_smooth,
        cv2.CV_32F,
        1,
        0,
        ksize=3
    ) / 8.0

    dq_dy = cv2.Sobel(
        q_smooth,
        cv2.CV_32F,
        0,
        1,
        ksize=3
    ) / 8.0

    # --------------------------------------------------------
    # Divergence of gradient
    # --------------------------------------------------------

    curvature = dp_dx + dq_dy

    return curvature


# ============================================================
# SURFACEFX-LIKE GRAY MAPPING
# ============================================================

def curvature_to_image(
        curvature,
        brightness=128,
        contrast=35,
        low_percentile=1,
        high_percentile=99,
        sign=1):

    curvature = curvature * sign

    # --------------------------------------------------------
    # Remove invalid values
    # --------------------------------------------------------

    valid = np.isfinite(curvature)

    values = curvature[valid]

    if len(values) == 0:
        return np.full(
            curvature.shape,
            brightness,
            dtype=np.uint8
        )

    # --------------------------------------------------------
    # Robust range
    # --------------------------------------------------------

    low = np.percentile(values, low_percentile)
    high = np.percentile(values, high_percentile)

    # Make range symmetric around zero
    max_abs = max(
        abs(low),
        abs(high)
    )

    if max_abs < 1e-8:
        return np.full(
            curvature.shape,
            brightness,
            dtype=np.uint8
        )

    # --------------------------------------------------------
    # Normalize curvature
    #
    # -1 -> strong concave
    #  0 -> flat
    # +1 -> strong convex
    # --------------------------------------------------------

    normalized = curvature / max_abs

    normalized = np.clip(
        normalized,
        -1,
        1
    )

    # --------------------------------------------------------
    # Convert to gray
    #
    # curvature = 0
    #       -> 128
    #
    # positive
    #       -> white
    #
    # negative
    #       -> black
    # --------------------------------------------------------

    output = (
        brightness +
        normalized * contrast
    )

    output = np.clip(
        output,
        0,
        255
    )

    output[~valid] = brightness

    return output.astype(np.uint8)


# ============================================================
# MAIN
# ============================================================

def main():

    print("Loading images...")

    # IMPORTANT:
    # Cognex order:
    #
    # Right
    # Bottom
    # Left
    # Top

    right  = load_gray(INPUT_RIGHT)
    bottom = load_gray(INPUT_BOTTOM)
    left   = load_gray(INPUT_LEFT)
    top    = load_gray(INPUT_TOP)

    print("Image size:", right.shape)

    # --------------------------------------------------------
    # Check dimensions
    # --------------------------------------------------------

    if not (
        right.shape ==
        bottom.shape ==
        left.shape ==
        top.shape
    ):
        raise ValueError(
            "All four images must have the same size"
        )

    images = [
        right,
        bottom,
        left,
        top
    ]

    # --------------------------------------------------------
    # Normalize illumination
    # --------------------------------------------------------

    print("Normalizing illumination...")

    images = normalize_images(images)

    # --------------------------------------------------------
    # Photometric stereo
    # --------------------------------------------------------

    print("Calculating surface normals...")

    Nx, Ny, Nz, albedo = photometric_stereo(images)

    # --------------------------------------------------------
    # Convert normals -> gradients
    # --------------------------------------------------------

    print("Calculating surface gradients...")

    p, q = normals_to_gradients(
        Nx,
        Ny,
        Nz
    )

    # --------------------------------------------------------
    # Calculate curvature
    # --------------------------------------------------------

    print("Calculating curvature...")

    curvature = calculate_curvature(
        p,
        q,
        sigma=SIGMA
    )

    # --------------------------------------------------------
    # Convert curvature to SurfaceFX-like image
    # --------------------------------------------------------

    print("Generating SurfaceFX-like image...")

    surfacefx = curvature_to_image(
        curvature,
        brightness=BRIGHTNESS,
        contrast=CONTRAST,
        low_percentile=LOW_PERCENTILE,
        high_percentile=HIGH_PERCENTILE,
        sign=CURVATURE_SIGN
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    cv2.imwrite(
        OUTPUT_FILE,
        surfacefx
    )

    print()
    print("====================================")
    print("SurfaceFX-like processing complete")
    print("====================================")
    print("Output:", OUTPUT_FILE)

    # --------------------------------------------------------
    # Optional diagnostic images
    # --------------------------------------------------------

    normal_x = ((Nx + 1) * 127.5)
    normal_y = ((Ny + 1) * 127.5)
    normal_z = ((Nz + 1) * 127.5)

    cv2.imwrite(
        "/mnt/data/normal_x_new.png",
        np.clip(normal_x, 0, 255).astype(np.uint8)
    )

    cv2.imwrite(
        "/mnt/data/normal_y_new.png",
        np.clip(normal_y, 0, 255).astype(np.uint8)
    )

    cv2.imwrite(
        "/mnt/data/normal_z_new.png",
        np.clip(normal_z, 0, 255).astype(np.uint8)
    )

    # Save curvature itself for debugging
    curvature_debug = curvature.copy()

    cmin = np.percentile(
        curvature_debug,
        LOW_PERCENTILE
    )

    cmax = np.percentile(
        curvature_debug,
        HIGH_PERCENTILE
    )

    curvature_debug = np.clip(
        curvature_debug,
        cmin,
        cmax
    )

    curvature_debug = (
        (curvature_debug - cmin) /
        (cmax - cmin + 1e-8) *
        255
    )

    cv2.imwrite(
        "/mnt/data/curvature_debug.png",
        curvature_debug.astype(np.uint8)
    )


if __name__ == "__main__":
    main()