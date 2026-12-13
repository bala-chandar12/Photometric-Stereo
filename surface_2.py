import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.sparse.linalg import LinearOperator, cg

# --------------------------- Configuration ---------------------------
BASE_DIR = Path(__file__).resolve().parent
IMAGE_DIR = BASE_DIR / 'images'
INPUTS = [IMAGE_DIR / n for n in ('Right.bmp', 'Bottom.bmp', 'Left.bmp', 'Top.bmp')]
# User-provided object ROI corners, ordered around the boundary:
# top-left, top-right, bottom-right, bottom-left.
# Original input order was (630,0), (1766,0), (600,2040), (1766,2040);
# the last two points are reordered here to avoid a self-crossing polygon.
OBJECT_CORNERS = np.array([
    (630, 0),
    (1766, 0),
    (1766, 2040),
    (600, 2040),
], dtype=np.int32)

# The previous BASE_POINTS are outside this new ROI, so they cannot be used
# as coplanar reference samples in this reconstruction.
REFERENCE_POINTS = None

# These are the same provisional, constant pair-average directions as the
# previous script. They are NOT calculated from STEP geometry.
LIGHTS = np.array([
    [+0.3155,  0.0000, 0.9489],  # Right
    [ 0.0000, +0.2506, 0.9681],  # Bottom
    [-0.3155,  0.0000, 0.9489],  # Left
    [ 0.0000, -0.2506, 0.9681],  # Top
], dtype=np.float64)
LIGHTS /= np.linalg.norm(LIGHTS, axis=1, keepdims=True)

SIGMA = 1.5
MIN_INTENSITY = 5       # for 8-bit images; adjust for 10/12-bit data
SATURATION = 250        # for 8-bit images; adjust for 10/12-bit data
MIN_VALID_LIGHTS = 4
MIN_NZ = 0.12
REGULARIZATION = 0.002
REFERENCE_WEIGHT = 10.0
MAXITER = 250
# Optional additional hand-drawn binary mask. If supplied, it is intersected
# with the polygon ROI. Leave None to use the four-corner polygon alone.
MASK_PATH = None


def load_images():
    imgs = []
    for path in INPUTS:
        im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if im is None:
            raise FileNotFoundError(f'Cannot read {path}')
        if im.ndim == 3:
            im = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        imgs.append(im.astype(np.float64))
    if len({im.shape for im in imgs}) != 1:
        raise ValueError('All four images must have identical dimensions')
    return imgs


def make_object_mask(images):
    """Create the ROI mask from the four user-supplied image coordinates."""
    h, w = images[0].shape
    corners = OBJECT_CORNERS.copy()

    if np.any(corners[:, 0] < 0) or np.any(corners[:, 0] >= w):
        raise ValueError(
            f"OBJECT_CORNERS x coordinates must be in [0, {w - 1}]. "
            f"Current x range: [{corners[:, 0].min()}, {corners[:, 0].max()}]"
        )
    if np.any(corners[:, 1] < 0) or np.any(corners[:, 1] >= h):
        raise ValueError(
            f"OBJECT_CORNERS y coordinates must be in [0, {h - 1}]. "
            f"Current y range: [{corners[:, 1].min()}, {corners[:, 1].max()}]"
        )

    polygon = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(polygon, [corners], 255)
    mask = polygon > 0

    # Optional user-drawn mask can further remove fixture/background regions
    # inside the quadrilateral; it can never add pixels outside the ROI.
    if MASK_PATH is not None:
        extra = cv2.imread(str(MASK_PATH), cv2.IMREAD_GRAYSCALE)
        if extra is None:
            raise FileNotFoundError(f"Cannot read optional mask: {MASK_PATH}")
        if extra.shape != (h, w):
            raise ValueError("Optional mask dimensions do not match input images")
        mask &= extra > 0

    cv2.imwrite(str(BASE_DIR / 'object_roi_preview.png'), mask.astype(np.uint8) * 255)
    return mask


def photometric_stereo_masked(images, object_mask):
    """Per-pixel least squares using only unsaturated, sufficiently bright lights."""
    stack = np.stack(images, axis=0)
    h, w = stack.shape[1:]
    obs_valid = (stack >= MIN_INTENSITY) & (stack < SATURATION)
    obs_valid &= object_mask[None, :, :]
    count = obs_valid.sum(axis=0)
    G = np.zeros((3, h, w), np.float64)
    good = np.zeros((h, w), bool)

    # Group pixels by their 4-bit observation-validity pattern. This avoids
    # solving a separate least-squares problem for every pixel.
    for bits in range(16):
        rows = [i for i in range(4) if bits & (1 << i)]
        if len(rows) < MIN_VALID_LIGHTS:
            continue
        pix = np.all(obs_valid[rows], axis=0)
        # Exclude pixels that have additional valid rows not represented here.
        exact = pix & (count == len(rows))
        if not np.any(exact):
            continue
        A = LIGHTS[rows]
        if np.linalg.matrix_rank(A) < 3 or np.linalg.cond(A) > 1e4:
            continue
        values = stack[rows][:, exact]
        G[:, exact] = np.linalg.lstsq(A, values, rcond=None)[0]
        good[exact] = True

    albedo = np.linalg.norm(G, axis=0)
    normals = G / np.maximum(albedo[None], 1e-10)
    nx, ny, nz = normals
    good &= np.isfinite(normals).all(axis=0) & (albedo > 1e-8) & (nz >= MIN_NZ)
    return nx, ny, nz, albedo, good


def masked_smooth(a, mask, sigma):
    weight = mask.astype(np.float32)
    numerator = cv2.GaussianBlur((np.nan_to_num(a) * weight).astype(np.float32), (0, 0), sigma)
    denominator = cv2.GaussianBlur(weight, (0, 0), sigma)
    out = numerator / np.maximum(denominator, 1e-6)
    out[~mask] = 0
    return out


def integrate_masked(p, q, mask, reference_points=None):
    """Weighted least-squares integration on valid horizontal/vertical edges."""
    p = np.asarray(p, np.float64); q = np.asarray(q, np.float64)
    mask = np.asarray(mask, bool)
    h, w = mask.shape
    # An edge contributes only when both endpoint pixels are valid.
    wx = (mask[:, :-1] & mask[:, 1:]).astype(np.float64)
    wy = (mask[:-1, :] & mask[1:, :]).astype(np.float64)
    px = np.nan_to_num(p[:, :-1]) * wx
    qy = np.nan_to_num(q[:-1, :]) * wy

    def Dx(z): return z[:, 1:] - z[:, :-1]
    def Dy(z): return z[1:, :] - z[:-1, :]
    def Dxt(a):
        out = np.zeros((h, w)); out[:, :-1] -= a; out[:, 1:] += a
        return out
    def Dyt(a):
        out = np.zeros((h, w)); out[:-1] -= a; out[1:] += a
        return out
    rhs = Dxt(px) + Dyt(qy)

    # Reference samples are constrained to be coplanar, not forced to zero
    # height and not used to flatten the polygon interior.
    pts = np.asarray(reference_points, np.int32).reshape(-1, 2) if reference_points is not None else np.empty((0, 2), np.int32)
    pts = np.array([(x, y) for x, y in pts if 0 <= x < w and 0 <= y < h and mask[y, x]], np.int32)
    ref_idx = (pts[:, 1], pts[:, 0]) if len(pts) >= 4 else None
    P = None
    if ref_idx is not None:
        xs, ys = pts[:, 0] / max(w, 1), pts[:, 1] / max(h, 1)
        A = np.column_stack([np.ones(len(pts)), xs, ys])
        P = np.eye(len(pts)) - A @ np.linalg.pinv(A)

    # Small diagonal term fixes the arbitrary constant offset. Curvature
    # regularization is applied only through the graph Laplacian on valid edges.
    def lap(z):
        return Dxt(wx * Dx(z)) + Dyt(wy * Dy(z))
    valid_count = max(int(mask.sum()), 1)
    def matvec(v):
        z = v.reshape(h, w)
        Lz = lap(z)
        result = Lz + REGULARIZATION * lap(Lz) + (1e-8 / valid_count) * z * mask
        result[~mask] = z[~mask]  # pin invalid pixels to zero; no cross-boundary edges
        if ref_idx is not None and REFERENCE_WEIGHT > 0:
            corr = P @ z[ref_idx]
            np.add.at(result, ref_idx, REFERENCE_WEIGHT * corr)
        return result.ravel()
    rhs[~mask] = 0
    op = LinearOperator((h*w, h*w), matvec=matvec, dtype=np.float64)
    try:
        z, info = cg(op, rhs.ravel(), rtol=1e-5, atol=0, maxiter=MAXITER)
    except TypeError:
        z, info = cg(op, rhs.ravel(), tol=1e-5, maxiter=MAXITER)
    if info != 0:
        print(f'WARNING: CG solver status={info}; increase MAXITER if needed')
    Z = z.reshape(h, w)
    Z[~mask] = np.nan
    vals = Z[mask]
    Z[mask] -= np.median(vals)
    if ref_idx is not None:
        rz = Z[ref_idx]
        print('Reference coplanarity RMS:', float(np.sqrt(np.mean((P @ np.nan_to_num(rz))**2))))
    return Z.astype(np.float32)


def save_normal(n, path):
    out = np.clip((n + 1) * 127.5, 0, 255).astype(np.uint8)
    cv2.imwrite(str(path), out)


def save_outputs(Z, mask):
    base = BASE_DIR
    finite = Z[mask]
    lo, hi = np.percentile(finite, [1, 99])
    display = np.zeros(Z.shape, np.uint8)
    display[mask] = np.clip((Z[mask] - lo) / max(hi-lo, 1e-9) * 255, 0, 255).astype(np.uint8)
    cv2.imwrite(str(base / 'height_map.png'), display)
    cv2.imwrite(str(base / 'mask_preview.png'), mask.astype(np.uint8) * 255)

    # 3D plot: NaNs leave holes outside the valid object rather than making walls.
    step = max(1, int(max(Z.shape) / 400))
    zz = Z[::step, ::step]
    yy, xx = np.mgrid[0:zz.shape[0], 0:zz.shape[1]]
    fig = plt.figure(figsize=(12, 9)); ax = fig.add_subplot(111, projection='3d')
    ax.plot_surface(xx*step, yy*step, zz, rstride=1, cstride=1, linewidth=0, antialiased=True)
    ax.set(xlabel='X (pixels)', ylabel='Y (pixels)', zlabel='Relative height', title='Masked photometric-stereo reconstruction')
    plt.tight_layout(); plt.savefig(base / 'surface_3d.png', dpi=180); plt.close(fig)

    # PLY with only valid vertices and faces whose four corners are valid.
    h, w = Z.shape
    ys, xs = np.mgrid[0:h:step, 0:w:step]
    zs = Z[::step, ::step]; ms = mask[::step, ::step]
    ids = np.full(ms.shape, -1, np.int64)
    ids[ms] = np.arange(ms.sum())
    verts = np.column_stack([xs[ms], ys[ms], zs[ms]])
    faces = []
    for y in range(ms.shape[0]-1):
        for x in range(ms.shape[1]-1):
            if ms[y,x] and ms[y,x+1] and ms[y+1,x] and ms[y+1,x+1]:
                a,b,c,d = ids[y,x],ids[y,x+1],ids[y+1,x],ids[y+1,x+1]
                faces.extend([(a,b,c),(b,d,c)])
    with open(base / 'surface.ply', 'w') as f:
        f.write('ply\nformat ascii 1.0\n')
        f.write(f'element vertex {len(verts)}\nproperty float x\nproperty float y\nproperty float z\n')
        f.write(f'element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n')
        for v in verts: f.write(f'{v[0]} {v[1]} {v[2]}\n')
        for face in faces: f.write(f'3 {face[0]} {face[1]} {face[2]}\n')


def main():
    print('Loading Right, Bottom, Left, Top images...')
    images = load_images()
    object_mask = make_object_mask(images)
    nx, ny, nz, albedo, valid = photometric_stereo_masked(images, object_mask)
    print(f'Polygon ROI coverage: {100*object_mask.mean():.2f}%')
    print(f'Valid-normal coverage: {100*valid.mean():.2f}%')
    for name, arr in [('Nx',nx),('Ny',ny),('Nz',nz),('Albedo',albedo)]:
        print(name, 'percentiles:', np.percentile(arr[valid], [1,50,99]) if valid.any() else 'NO VALID PIXELS')
    if not valid.any(): raise RuntimeError('No valid normals. Check intensity thresholds and mask.')
    save_normal(np.where(valid,nx,0), BASE_DIR/'normal_x.png')
    save_normal(np.where(valid,ny,0), BASE_DIR/'normal_y.png')
    save_normal(np.where(valid,nz,0), BASE_DIR/'normal_z.png')

    nz_safe = np.maximum(nz, MIN_NZ)
    p = -nx / nz_safe
    q = -ny / nz_safe
    p[~valid] = 0; q[~valid] = 0
    p = masked_smooth(p, valid, SIGMA)
    q = masked_smooth(q, valid, SIGMA)
    print('p percentiles:', np.percentile(p[valid], [1,50,99]))
    print('q percentiles:', np.percentile(q[valid], [1,50,99]))

    Z = integrate_masked(p, q, valid, REFERENCE_POINTS)
    print('Height percentiles:', np.nanpercentile(Z, [1,50,99]))
    print('Height min/max:', np.nanmin(Z), np.nanmax(Z))
    save_outputs(Z, valid)
    print('Saved: object_roi_preview.png, mask_preview.png, normal_x/y/z.png, height_map.png, surface_3d.png, surface.ply')

if __name__ == '__main__':
    main()
