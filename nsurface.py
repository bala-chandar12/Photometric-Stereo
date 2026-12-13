import cv2

import numpy as np



from pathlib import Path

from scipy.fft import dctn, idctn

import matplotlib.pyplot as plt





# ============================================================

# PATHS

# ============================================================



BASE_DIR = Path(__file__).resolve().parent

IMAGE_DIR = BASE_DIR / "images"



INPUT_RIGHT = str(IMAGE_DIR / "Right.bmp")

INPUT_BOTTOM = str(IMAGE_DIR / "Bottom.bmp")

INPUT_LEFT = str(IMAGE_DIR / "Left.bmp")

INPUT_TOP = str(IMAGE_DIR / "Top.bmp")



OUTPUT_HEIGHT = str(BASE_DIR / "height_map.png")

OUTPUT_3D = str(BASE_DIR / "surface_3d.png")

OUTPUT_PLY = str(BASE_DIR / "surface.ply")



OUTPUT_NX = str(BASE_DIR / "normal_x.png")

OUTPUT_NY = str(BASE_DIR / "normal_y.png")

OUTPUT_NZ = str(BASE_DIR / "normal_z.png")





# ============================================================

# USER PARAMETERS

# ============================================================



print()

print("==========================================")

print("       Photometric Stereo 3D")

print("==========================================")



SIGMA = float(

    input("Enter smoothing Sigma [1.5]: ") or 1.5

)



HEIGHT_SCALE = float(

    input("Enter height scale [1.0]: ") or 1.0

)



XY_SCALE = float(

    input("Enter XY pixel scale [1.0]: ") or 1.0

)





# Known-flat reference region: (x, y) pixel coordinates.
BASE_POINTS = np.array([
    (420, 500),
    (430, 1350),
    (2000, 1350),
    (2000, 500),
], dtype=np.int32)

# The four points are coplanar reference samples, NOT a flat region mask.
# Do not call flatten_using_quadrilateral() over the polygon interior.


# ============================================================

# LOAD IMAGE

# ============================================================



def load_gray(path):



    image = cv2.imread(

        path,

        cv2.IMREAD_GRAYSCALE

    )



    if image is None:

        raise FileNotFoundError(

            f"\nCould not load image:\n{path}\n"

        )



    return image.astype(np.float32)





# ============================================================

# NORMALIZE FOUR LIGHT IMAGES

# ============================================================



def normalize_images(images):



    """

    Normalize global brightness differences between

    the four directional images.

    """



    medians = []



    for image in images:



        # Ignore extremely dark pixels

        threshold = np.percentile(

            image,

            10

        )



        valid = image[

            image > threshold

        ]



        if len(valid) == 0:



            median = 1.0



        else:



            median = np.median(

                valid

            )



        medians.append(

            median

        )



    reference = np.mean(

        medians

    )



    normalized = []



    for image, median in zip(

        images,

        medians

    ):



        gain = (

            reference /

            (median + 1e-8)

        )



        normalized_image = (

            image * gain

        )



        normalized.append(

            normalized_image

        )



    return normalized





# ============================================================

# PHOTOMETRIC STEREO

# ============================================================



def photometric_stereo(images):



    """

    Input order:



        Right

        Bottom

        Left

        Top



    Coordinate system:



        +X = right

        +Y = down

        +Z = toward camera

    """



    right, bottom, left, top = images



    height, width = right.shape



    # --------------------------------------------------------
    # STEP-informed pair-average light directions
    # --------------------------------------------------------
    # STEP emitter-pair centers (mm, CAD frame):
    #   Top:    (+/-20.2, +24.6, 41.67)
    #   Bottom: (+/-20.2, -24.6, 41.67)
    #   Left:   (-31.6, +/-9.1, 41.67)
    #   Right:  (+31.6, +/-9.1, 41.67)
    # Assumed target plane is about 95.04 mm in front of the LED plane.
    # Convert CAD y-up to image y-down. Directions point from surface to light.
    # Order MUST match the images: Right, Bottom, Left, Top.
    # These are center-field directions; finite-distance per-pixel modeling
    # additionally requires calibrated pixel-to-mm scale and optical-axis mapping.
    L = np.array([
        [ +0.3155,  0.0000, 0.9489],  # Right pair
        [  0.0000, +0.2506, 0.9681],  # Bottom pair (image y positive/down)
        [ -0.3155,  0.0000, 0.9489],  # Left pair
        [  0.0000, -0.2506, 0.9681],  # Top pair (image y negative/up)
    ], dtype=np.float32)



    # Normalize light vectors

    L = L / np.linalg.norm(

        L,

        axis=1,

        keepdims=True

    )



    # --------------------------------------------------------

    # Intensity matrix

    #

    # Shape:

    #

    #       4 x pixels

    #

    # --------------------------------------------------------



    I = np.stack(

        [

            right,

            bottom,

            left,

            top

        ],

        axis=0

    )



    I = I.reshape(

        4,

        -1

    )



    # --------------------------------------------------------

    # Pseudo inverse of light matrix

    # --------------------------------------------------------



    L_pinv = np.linalg.pinv(

        L

    )



    # --------------------------------------------------------

    # Solve:

    #

    # I = L G

    #

    # G = rho * N

    # --------------------------------------------------------



    G = L_pinv @ I



    G = G.reshape(

        3,

        height,

        width

    )



    # --------------------------------------------------------

    # Albedo

    # --------------------------------------------------------



    albedo = np.linalg.norm(

        G,

        axis=0

    )



    # --------------------------------------------------------

    # Surface normals

    # --------------------------------------------------------



    normals = (

        G /

        (

            albedo[None, :, :]

            + 1e-8

        )

    )



    Nx = normals[0]

    Ny = normals[1]

    Nz = normals[2]



    return (

        Nx,

        Ny,

        Nz,

        albedo

    )





# ============================================================

# SAVE NORMAL IMAGE

# ============================================================



def save_normal(

    normal,

    filename

):



    image = (

        (normal + 1.0)

        * 127.5

    )



    image = np.clip(

        image,

        0,

        255

    )



    cv2.imwrite(

        filename,

        image.astype(np.uint8)

    )





# ============================================================

# NORMAL -> SURFACE GRADIENT

# ============================================================



def normal_to_gradient(

    Nx,

    Ny,

    Nz

):



    """

    Convert surface normal into:



        p = dz/dx

        q = dz/dy



    """



    # --------------------------------------------------------

    # Avoid division by values close to zero

    # --------------------------------------------------------



    Nz_safe = np.where(

        np.abs(Nz) < 0.05,

        np.where(Nz < 0, -0.05, 0.05),

        Nz

    )



    # --------------------------------------------------------

    # Surface gradients

    # --------------------------------------------------------



    p = -Nx / Nz_safe

    q = -Ny / Nz_safe
    print("p percentiles:", np.percentile(p, [1, 50, 99]))
    print("q percentiles:", np.percentile(q, [1, 50, 99]))  




    # --------------------------------------------------------

    # Remove unstable extreme values

    # --------------------------------------------------------
    #print("Base p mean:", np.mean(base_p))
    #print("Base q mean:", np.mean(base_q))
    # Diagnostic run: leave gradients unclipped so their true range can be inspected.




    return (

        p.astype(np.float32),

        q.astype(np.float32)

    )





# ============================================================

# SMOOTH GRADIENTS

# ============================================================



def smooth_gradients(

    p,

    q,

    sigma

):



    """

    Smooth p and q before integration.



    Sigma controls the spatial smoothing scale.

    """



    p_smooth = cv2.GaussianBlur(

        p,

        (0, 0),

        sigma

    )



    q_smooth = cv2.GaussianBlur(

        q,

        (0, 0),

        sigma

    )



    return (

        p_smooth,

        q_smooth

    )





# ============================================================

# POISSON RECONSTRUCTION

# ============================================================



def poisson_reconstruction(p, q, regularization=0.02, reference_points=None,
                           reference_weight=10.0, maxiter=120, tolerance=1e-5):
    """Regularized global gradient integration using matrix-free conjugate gradients.

    Minimizes gradient mismatch + curvature regularization. If reference_points
    are provided, their reconstructed heights are softly encouraged to lie on
    one plane (the plane is estimated from their current heights). This is a
    weak coplanarity constraint, not a known absolute-height constraint.

    regularization: start around 0.001-0.05; larger values suppress curvature
                    more strongly but can erase real shape.
    reference_points: (x, y) coordinates known to be coplanar, not a flat ROI.
    """
    from scipy.sparse.linalg import LinearOperator, cg

    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    if p.shape != q.shape or p.ndim != 2:
        raise ValueError("p and q must be 2D arrays with identical shapes")
    if regularization < 0:
        raise ValueError("regularization must be non-negative")

    h, w = p.shape
    print(f"Regularized global integration: lambda={regularization}")

    # Forward differences and their exact adjoints. Last column/row has no edge.
    def dx(z):
        out = np.zeros_like(z)
        out[:, :-1] = z[:, 1:] - z[:, :-1]
        return out

    def dy(z):
        out = np.zeros_like(z)
        out[:-1, :] = z[1:, :] - z[:-1, :]
        return out

    def dx_t(a):
        out = np.zeros_like(a)
        out[:, 0] = -a[:, 0]
        if w > 2:
            out[:, 1:-1] = a[:, :-2] - a[:, 1:-1]
        if w > 1:
            out[:, -1] = a[:, -2]
        return out

    def dy_t(a):
        out = np.zeros_like(a)
        out[0, :] = -a[0, :]
        if h > 2:
            out[1:-1, :] = a[:-2, :] - a[1:-1, :]
        if h > 1:
            out[-1, :] = a[-2, :]
        return out

    # Curvature operator L = D_x^T D_x + D_y^T D_y.
    def lap(z):
        return dx_t(dx(z)) + dy_t(dy(z))

    # Build a coplanarity projection for the four (or more) reference points.
    # P removes the best-fit plane component from the vector of sampled heights.
    ref_indices = None
    ref_projection = None
    if reference_points is not None:
        pts = np.asarray(reference_points, dtype=np.int32).reshape(-1, 2)
        valid = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
        pts = pts[valid]
        if len(pts) >= 4:
            xs, ys = pts[:, 0].astype(float), pts[:, 1].astype(float)
            A = np.column_stack([np.ones(len(pts)), xs / max(w, 1), ys / max(h, 1)])
            ref_projection = np.eye(len(pts)) - A @ np.linalg.pinv(A)
            ref_indices = (ys.astype(int), xs.astype(int))
        else:
            print("Warning: need at least four valid reference points; skipping coplanarity constraint")

    # Right-hand side for minimizing ||Dx(Z)-p||^2 + ||Dy(Z)-q||^2.
    rhs = dx_t(p) + dy_t(q)

    # Anchor the global height offset with a tiny mean penalty; otherwise the
    # gradient objective has an arbitrary constant-height null space.
    mean_weight = 1e-6

    def apply_operator(z_flat):
        z = z_flat.reshape(h, w)
        Lz = lap(z)
        result = Lz + regularization * lap(Lz) + mean_weight * np.mean(z)
        if ref_indices is not None and reference_weight > 0:
            sampled = z[ref_indices]
            correction = ref_projection @ sampled
            # Scatter the projected residual back to the reference pixels.
            np.add.at(result, ref_indices, reference_weight * correction)
        return result.ravel()

    operator = LinearOperator((h * w, h * w), matvec=apply_operator, dtype=np.float64)
    rhs_flat = rhs.ravel()
    print("Solving with conjugate gradients (matrix-free; no dense matrix)...")
    try:
        solution, info = cg(operator, rhs_flat, rtol=tolerance, atol=0.0, maxiter=maxiter)
    except TypeError:  # compatibility with older SciPy
        solution, info = cg(operator, rhs_flat, tol=tolerance, maxiter=maxiter)
    if info == 0:
        print("Conjugate gradients converged successfully.")
    elif info > 0:
        print(f"WARNING: conjugate gradients did not reach tolerance within {info} iterations.")
    else:
        print(f"ERROR: conjugate-gradient solver breakdown (info={info}).")

    Z = solution.reshape(h, w)
    Z -= np.mean(Z)

    # Quantify how well the reconstructed height map reproduces the input gradients.
    residual_p = dx(Z) - p
    residual_q = dy(Z) - q
    rmse_p = float(np.sqrt(np.mean(residual_p[:, :-1] ** 2)))
    rmse_q = float(np.sqrt(np.mean(residual_q[:-1, :] ** 2)))
    print(f"Gradient residual RMSE: p={rmse_p:.6f}, q={rmse_q:.6f}")
    print("p residual percentiles:", np.percentile(residual_p[:, :-1], [1, 50, 99]))
    print("q residual percentiles:", np.percentile(residual_q[:-1, :], [1, 50, 99]))
    print("Integration complete. Height percentiles:", np.percentile(Z, [1, 50, 99]))

    if ref_indices is not None:
        ref_z = Z[ref_indices]
        xs, ys = ref_indices[1].astype(float), ref_indices[0].astype(float)
        Aref = np.column_stack([np.ones(len(xs)), xs / max(w, 1), ys / max(h, 1)])
        fit, *_ = np.linalg.lstsq(Aref, ref_z, rcond=None)
        ref_error = ref_z - Aref @ fit
        print("Reference-point coplanarity residuals:", np.round(ref_error, 6))
        print("Reference-point coplanarity RMS:", float(np.sqrt(np.mean(ref_error ** 2))))

    return Z.astype(np.float32)

# ============================================================

# REMOVE HEIGHT OFFSET

# ============================================================



def flatten_using_quadrilateral(Z, points, degree=2, iterations=5):
    """Remove broad reconstruction distortion using a known-flat quadrilateral.

    points are (x, y) image coordinates. A robust polynomial is fitted to
    pixels inside the quadrilateral, reducing the influence of grooves/features.
    degree=1 removes tilt; degree=2 also removes broad bowing.
    """
    h, w = Z.shape
    points = np.asarray(points, dtype=np.int32)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [points], 1)

    ys, xs = np.nonzero((mask == 1) & np.isfinite(Z))
    xv = (xs.astype(np.float64) - w / 2) / w
    yv = (ys.astype(np.float64) - h / 2) / h
    zv = Z[ys, xs].astype(np.float64)

    def design(x, y):
        if degree == 1:
            return np.column_stack([np.ones_like(x), x, y])
        if degree == 2:
            return np.column_stack([np.ones_like(x), x, y, x*x, x*y, y*y])
        raise ValueError("degree must be 1 or 2")

    required = 3 if degree == 1 else 6
    if zv.size < required:
        raise ValueError("Not enough valid pixels inside reference quadrilateral")

    A = design(xv, yv)
    keep = np.ones(zv.shape, dtype=bool)
    for _ in range(iterations):
        coefficients, *_ = np.linalg.lstsq(A[keep], zv[keep], rcond=None)
        residual = zv - A @ coefficients
        center = np.median(residual[keep])
        mad = np.median(np.abs(residual[keep] - center))
        threshold = max(3.0 * 1.4826 * mad, 1e-8)
        new_keep = np.abs(residual - center) <= threshold
        if new_keep.sum() < required or np.array_equal(new_keep, keep):
            break
        keep = new_keep

    coefficients, *_ = np.linalg.lstsq(A[keep], zv[keep], rcond=None)

    # Evaluate the polynomial with broadcast 1D coordinates to avoid allocating
    # a huge (height*width x 6) design matrix for 4096x3000 images.
    xline = (np.arange(w, dtype=np.float64) - w / 2) / w
    yline = (np.arange(h, dtype=np.float64) - h / 2) / h
    X = xline[None, :]
    Y = yline[:, None]
    if degree == 1:
        background = coefficients[0] + coefficients[1]*X + coefficients[2]*Y
    else:
        background = (coefficients[0] + coefficients[1]*X + coefficients[2]*Y
                      + coefficients[3]*X*X + coefficients[4]*X*Y
                      + coefficients[5]*Y*Y)

    return (Z - background).astype(np.float32)


def center_height(Z):
    """Set the arbitrary global height offset to zero median."""
    return Z - np.median(Z)


def save_height_map(

    Z,

    filename

):



    """

    Convert relative Z into an 8-bit visualization.



    IMPORTANT:

    This does NOT change the actual Z used for the 3D model.

    """



    low = np.percentile(

        Z,

        1

    )



    high = np.percentile(

        Z,

        99

    )



    Z_display = np.clip(

        Z,

        low,

        high

    )



    image = (

        (

            Z_display - low

        )

        /

        (

            high - low + 1e-8

        )

        *

        255.0

    )



    image = np.clip(

        image,

        0,

        255

    )



    cv2.imwrite(

        filename,

        image.astype(

            np.uint8

        )

    )





# ============================================================

# SAVE 3D VISUALIZATION

# ============================================================



def save_3d_surface(

    Z,

    filename,

    xy_scale=1.0,

    height_scale=1.0

):



    print(

        "Creating 3D visualization..."

    )



    height, width = Z.shape



    # --------------------------------------------------------

    # Downsample ONLY for visualization

    # --------------------------------------------------------



    step = max(

        1,

        int(

            max(height, width)

            /

            400

        )

    )



    Z_small = Z[

        ::step,

        ::step

    ]



    # --------------------------------------------------------

    # Coordinates

    # --------------------------------------------------------



    y, x = np.mgrid[

        0:Z_small.shape[0],

        0:Z_small.shape[1]

    ]



    x = (

        x

        * step

        * xy_scale

    )



    y = (

        y

        * step

        * xy_scale

    )



    z = (

        Z_small

        * height_scale

    )



    # --------------------------------------------------------

    # Figure

    # --------------------------------------------------------



    fig = plt.figure(

        figsize=(12, 9)

    )



    ax = fig.add_subplot(

        111,

        projection="3d"

    )



    ax.plot_surface(

        x,

        y,

        z,

        rstride=1,

        cstride=1,

        linewidth=0,

        antialiased=True

    )



    ax.set_xlabel(

        "X"

    )



    ax.set_ylabel(

        "Y"

    )



    ax.set_zlabel(

        "Height"

    )



    ax.set_title(

        "Reconstructed 3D Surface"

    )



    ax.view_init(

        elev=35,

        azim=-120

    )



    plt.tight_layout()



    plt.savefig(

        filename,

        dpi=200

    )



    plt.close()



    print(

        "3D visualization saved:"

    )



    print(

        filename

    )





# ============================================================

# SAVE PLY

# ============================================================



def save_ply(

    Z,

    filename,

    xy_scale=1.0,

    height_scale=1.0

):



    """

    Save reconstructed surface as an ASCII PLY mesh.

    """



    print(

        "Creating PLY mesh..."

    )



    height, width = Z.shape



    # --------------------------------------------------------

    # Downsample for manageable mesh

    # --------------------------------------------------------



    step = max(

        1,

        int(

            max(height, width)

            /

            500

        )

    )



    Z_small = Z[

        ::step,

        ::step

    ]



    h2, w2 = Z_small.shape



    # --------------------------------------------------------

    # Vertices

    # --------------------------------------------------------



    vertices = []



    for y in range(h2):



        for x in range(w2):



            X = (

                x

                * step

                * xy_scale

            )



            Y = (

                y

                * step

                * xy_scale

            )



            ZZ = (

                Z_small[y, x]

                * height_scale

            )



            vertices.append(

                (

                    X,

                    Y,

                    ZZ

                )

            )



    # --------------------------------------------------------

    # Faces

    # --------------------------------------------------------



    faces = []



    for y in range(

        h2 - 1

    ):



        for x in range(

            w2 - 1

        ):



            i = (

                y * w2

                +

                x

            )



            # Triangle 1

            faces.append(

                (

                    i,

                    i + 1,

                    i + w2

                )

            )



            # Triangle 2

            faces.append(

                (

                    i + 1,

                    i + w2 + 1,

                    i + w2

                )

            )



    # --------------------------------------------------------

    # Write PLY

    # --------------------------------------------------------



    with open(

        filename,

        "w"

    ) as f:



        f.write(

            "ply\n"

        )



        f.write(

            "format ascii 1.0\n"

        )



        f.write(

            f"element vertex "

            f"{len(vertices)}\n"

        )



        f.write(

            "property float x\n"

        )



        f.write(

            "property float y\n"

        )



        f.write(

            "property float z\n"

        )



        f.write(

            f"element face "

            f"{len(faces)}\n"

        )



        f.write(

            "property list uchar int "

            "vertex_indices\n"

        )



        f.write(

            "end_header\n"

        )



        # ----------------------------------------------------

        # Vertices

        # ----------------------------------------------------



        for vertex in vertices:



            f.write(

                f"{vertex[0]} "

                f"{vertex[1]} "

                f"{vertex[2]}\n"

            )



        # ----------------------------------------------------

        # Faces

        # ----------------------------------------------------



        for face in faces:



            f.write(

                f"3 "

                f"{face[0]} "

                f"{face[1]} "

                f"{face[2]}\n"

            )



    print(

        "PLY saved:"

    )



    print(

        filename

    )





# ============================================================

# MAIN

# ============================================================



def main():



    # ========================================================

    # LOAD

    # ========================================================



    print()

    print(

        "Loading images..."

    )



    right = load_gray(

        INPUT_RIGHT

    )



    bottom = load_gray(

        INPUT_BOTTOM

    )



    left = load_gray(

        INPUT_LEFT

    )



    top = load_gray(

        INPUT_TOP

    )



    # ========================================================

    # CHECK IMAGE SIZE

    # ========================================================



    if not (

        right.shape

        ==

        bottom.shape

        ==

        left.shape

        ==

        top.shape

    ):



        raise ValueError(

            "All four images must have "

            "identical dimensions."

        )



    print(

        "Image size:",

        right.shape

    )



    # ========================================================

    # COGNEX ORDER

    #

    # Right

    # Bottom

    # Left

    # Top

    # ========================================================



    images = [

        right,

        bottom,

        left,

        top

    ]



    # ========================================================

    # NORMALIZE

    # ========================================================



    print(

        "Normalizing illumination..."

    )



    #images = normalize_images( images )



    # ========================================================

    # PHOTOMETRIC STEREO

    # ========================================================



    print(

        "Estimating surface normals..."

    )



    Nx, Ny, Nz, albedo = (

        photometric_stereo(

            images

        )

    )

    normal_magnitude = np.sqrt(Nx**2 + Ny**2 + Nz**2)

    print("Normal magnitude percentiles:",
      np.nanpercentile(normal_magnitude, [1, 50, 99]))

    print("Nx percentiles:", np.nanpercentile(Nx, [1, 50, 99]))
    print("Ny percentiles:", np.nanpercentile(Ny, [1, 50, 99]))
    print("Nz percentiles:", np.nanpercentile(Nz, [1, 50, 99]))



    # ========================================================

    # SAVE NORMAL MAPS

    # ========================================================



    print(

        "Saving normal maps..."

    )



    save_normal(

        Nx,

        OUTPUT_NX

    )



    save_normal(

        Ny,

        OUTPUT_NY

    )



    save_normal(

        Nz,

        OUTPUT_NZ

    )



    print(

        "Normal maps saved."

    )



    # ========================================================

    # NORMAL -> GRADIENT

    # ========================================================



    print(

        "Calculating surface gradients..."

    )



    p, q = normal_to_gradient(
        Nx,
        Ny,
        Nz
    )

    # Visualize raw gradients before smoothing (diagnostic only).
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    im0 = axes[0].imshow(p, cmap="coolwarm", vmin=-1, vmax=1)
    axes[0].set_title("Raw gradient p = -Nx / Nz")
    plt.colorbar(im0, ax=axes[0])

    im1 = axes[1].imshow(q, cmap="coolwarm", vmin=-1, vmax=1)
    axes[1].set_title("Raw gradient q = -Ny / Nz")
    plt.colorbar(im1, ax=axes[1])
    plt.tight_layout()
    plt.show()

    # Smooth exactly once; repeated Gaussian smoothing can erase real detail.
    print(f"Smoothing gradients once with Sigma={SIGMA}")
    p, q = smooth_gradients(p, q, sigma=SIGMA)

    # ========================================================

    # POISSON

    # ========================================================



    # ========================================================



    print("Using STEP-informed pair-average illumination directions.")
    print("Reference points constrain coplanarity only; the quadrilateral interior is NOT flattened.")
    print(

        "Starting Poisson reconstruction..."

    )



    Z = poisson_reconstruction(
        p, q,
        regularization=0.02,
        reference_points=BASE_POINTS,
        reference_weight=10.0,
        maxiter=120,
        tolerance=1e-5,
    )



    # ========================================================

    # CENTER HEIGHT

    # ========================================================



    # Base-plane correction is intentionally disabled for this diagnostic run.
    # Inspect the raw reconstruction and the flat-base gradient statistics first.
    # Z = flatten_using_quadrilateral(Z, points=BASE_POINTS, degree=1)

    Z = center_height(

        Z

    )



    # ========================================================

    # HEIGHT SCALE

    # ========================================================



    Z = (

        Z

        *

        HEIGHT_SCALE

    )



    # ========================================================

    # SAVE HEIGHT MAP

    # ========================================================



    save_height_map(

        Z,

        OUTPUT_HEIGHT

    )



    print(

        "Height map saved:"

    )



    print(

        OUTPUT_HEIGHT

    )



    # ========================================================

    # 3D VISUALIZATION

    # ========================================================



    save_3d_surface(

        Z,

        OUTPUT_3D,

        xy_scale=XY_SCALE,

        height_scale=1.0

    )



    # ========================================================

    # PLY

    # ========================================================



    save_ply(

        Z,

        OUTPUT_PLY,

        xy_scale=XY_SCALE,

        height_scale=1.0

    )



    # ========================================================

    # STATISTICS

    # ========================================================



    print()

    print(

        "=========================================="

    )



    print(

        "       3D RECONSTRUCTION COMPLETE"

    )



    print(

        "=========================================="

    )



    print(

        f"Height minimum : "

        f"{Z.min():.6f}"

    )



    print(

        f"Height maximum : "

        f"{Z.max():.6f}"

    )



    print(

        f"Height mean    : "

        f"{Z.mean():.6f}"

    )



    print()



    print(

        "Normal X:"

    )

    print(

        OUTPUT_NX

    )



    print(

        "Normal Y:"

    )

    print(

        OUTPUT_NY

    )



    print(

        "Normal Z:"

    )

    print(

        OUTPUT_NZ

    )



    print()



    print(

        "Height map:"

    )

    print(

        OUTPUT_HEIGHT

    )



    print()



    print(

        "3D visualization:"

    )

    print(

        OUTPUT_3D

    )



    print()



    print(

        "PLY 3D model:"

    )

    print(

        OUTPUT_PLY

    )



    print()





# ============================================================

# RUN

# ============================================================



if __name__ == "__main__":



    main()