import cv2
import numpy as np
import os


# ============================================================
# CONFIGURATION
# ============================================================

IMAGE_DIR = "images"
OUTPUT_DIR = "output"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# Input images
TOP_IMAGE = os.path.join(IMAGE_DIR, "top.bmp")
RIGHT_IMAGE = os.path.join(IMAGE_DIR, "right.bmp")
BOTTOM_IMAGE = os.path.join(IMAGE_DIR, "bottom.bmp")
LEFT_IMAGE = os.path.join(IMAGE_DIR, "left.bmp")


# ============================================================
# LOAD IMAGE
# ============================================================

def load_image(path):

    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise FileNotFoundError(
            f"Could not load image: {path}"
        )

    return image.astype(np.float32)


I_top = load_image(TOP_IMAGE)
I_right = load_image(RIGHT_IMAGE)
I_bottom = load_image(BOTTOM_IMAGE)
I_left = load_image(LEFT_IMAGE)


# ============================================================
# CHECK IMAGE SIZE
# ============================================================

h, w = I_top.shape

images = [
    I_top,
    I_right,
    I_bottom,
    I_left
]

for i, img in enumerate(images):

    if img.shape != (h, w):

        raise ValueError(
            f"Image {i} has different size: "
            f"{img.shape}"
        )


print(f"Image size: {w} x {h}")


# ============================================================
# LIGHT DIRECTIONS
#
#             TOP
#              ↓
#
#       LEFT  PART  RIGHT
#
#              ↑
#           BOTTOM
#
# ============================================================

L = np.array([
    [0, -1, 1],      # TOP
    [1,  0, 1],      # RIGHT
    [0,  1, 1],      # BOTTOM
    [-1, 0, 1]       # LEFT
], dtype=np.float32)


# Normalize light vectors

L = L / np.linalg.norm(
    L,
    axis=1,
    keepdims=True
)


print("\nLight directions:")
print(L)


# ============================================================
# PSEUDOINVERSE
# ============================================================

L_pinv = np.linalg.pinv(L)


# ============================================================
# STACK FOUR IMAGES
# ============================================================

I = np.stack([
    I_top,
    I_right,
    I_bottom,
    I_left
], axis=0)


# Shape:
#
# 4 x H x W
#

I = I.reshape(4, -1)


# ============================================================
# PHOTOMETRIC STEREO
#
# I = L * G
#
# G = L+ * I
#
# ============================================================

G = L_pinv @ I


gx = G[0]
gy = G[1]
gz = G[2]


# ============================================================
# ALBEDO
# ============================================================

albedo = np.sqrt(
    gx ** 2 +
    gy ** 2 +
    gz ** 2
)

albedo = albedo.reshape(h, w)


# ============================================================
# SURFACE NORMAL
# ============================================================

norm = np.sqrt(
    gx ** 2 +
    gy ** 2 +
    gz ** 2
)

norm = np.maximum(norm, 1e-8)


nx = gx / norm
ny = gy / norm
nz = gz / norm


nx = nx.reshape(h, w)
ny = ny.reshape(h, w)
nz = nz.reshape(h, w)


# ============================================================
# NORMAL MAP
# ============================================================

normal_map = np.zeros(
    (h, w, 3),
    dtype=np.float32
)

normal_map[:, :, 0] = nx
normal_map[:, :, 1] = ny
normal_map[:, :, 2] = nz


# Convert [-1,+1] → [0,255]

normal_visual = (
    (normal_map + 1.0)
    * 0.5
    * 255.0
)

normal_visual = np.clip(
    normal_visual,
    0,
    255
).astype(np.uint8)


# ============================================================
# SURFACE GRADIENT
#
# p = dz/dx
# q = dz/dy
# ============================================================

epsilon = 1e-6

p = -nx / (nz + epsilon)

q = -ny / (nz + epsilon)


# ============================================================
# SURFACE SLOPE
# ============================================================

slope = np.sqrt(
    p ** 2 +
    q ** 2
)


# ============================================================
# NORMAL CHANGE
#
# Detect rapid changes in surface orientation
# ============================================================

nx_dx = cv2.Sobel(
    nx,
    cv2.CV_32F,
    1,
    0,
    ksize=3
)

nx_dy = cv2.Sobel(
    nx,
    cv2.CV_32F,
    0,
    1,
    ksize=3
)


ny_dx = cv2.Sobel(
    ny,
    cv2.CV_32F,
    1,
    0,
    ksize=3
)

ny_dy = cv2.Sobel(
    ny,
    cv2.CV_32F,
    0,
    1,
    ksize=3
)


nz_dx = cv2.Sobel(
    nz,
    cv2.CV_32F,
    1,
    0,
    ksize=3
)

nz_dy = cv2.Sobel(
    nz,
    cv2.CV_32F,
    0,
    1,
    ksize=3
)


normal_change = np.sqrt(
    nx_dx ** 2 +
    nx_dy ** 2 +
    ny_dx ** 2 +
    ny_dy ** 2 +
    nz_dx ** 2 +
    nz_dy ** 2
)


# ============================================================
# DIRECTIONAL DIFFERENCE
#
# Simple LumiTrax-like approach
# ============================================================

dx = I_right - I_left

dy = I_bottom - I_top


directional_shape = np.sqrt(
    dx ** 2 +
    dy ** 2
)


# ============================================================
# NORMALIZATION FUNCTION
# ============================================================

def normalize_image(image):

    image = np.nan_to_num(
        image,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    result = cv2.normalize(
        image,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    return result.astype(np.uint8)


# ============================================================
# CONVERT TO 8-BIT IMAGES
# ============================================================

albedo_img = normalize_image(albedo)

nx_img = normalize_image(nx)

ny_img = normalize_image(ny)

nz_img = normalize_image(nz)

slope_img = normalize_image(slope)

normal_change_img = normalize_image(
    normal_change
)

directional_shape_img = normalize_image(
    directional_shape
)


# ============================================================
# SAVE ORIGINAL FOUR IMAGES
# ============================================================

cv2.imwrite(
    os.path.join(OUTPUT_DIR, "input_top.png"),
    I_top.astype(np.uint8)
)

cv2.imwrite(
    os.path.join(OUTPUT_DIR, "input_right.png"),
    I_right.astype(np.uint8)
)

cv2.imwrite(
    os.path.join(OUTPUT_DIR, "input_bottom.png"),
    I_bottom.astype(np.uint8)
)

cv2.imwrite(
    os.path.join(OUTPUT_DIR, "input_left.png"),
    I_left.astype(np.uint8)
)


# ============================================================
# SAVE PHOTOMETRIC STEREO RESULTS
# ============================================================

cv2.imwrite(
    os.path.join(OUTPUT_DIR, "albedo.png"),
    albedo_img
)

cv2.imwrite(
    os.path.join(OUTPUT_DIR, "normal_map.png"),
    normal_visual
)

cv2.imwrite(
    os.path.join(OUTPUT_DIR, "normal_x.png"),
    nx_img
)

cv2.imwrite(
    os.path.join(OUTPUT_DIR, "normal_y.png"),
    ny_img
)

cv2.imwrite(
    os.path.join(OUTPUT_DIR, "normal_z.png"),
    nz_img
)

cv2.imwrite(
    os.path.join(OUTPUT_DIR, "surface_slope.png"),
    slope_img
)

cv2.imwrite(
    os.path.join(OUTPUT_DIR, "normal_change.png"),
    normal_change_img
)

cv2.imwrite(
    os.path.join(OUTPUT_DIR, "directional_shape.png"),
    directional_shape_img
)


# ============================================================
# DONE
# ============================================================

print("\nProcessing completed.")

print(f"Results saved to: {OUTPUT_DIR}")

print("\nGenerated files:")

for filename in sorted(os.listdir(OUTPUT_DIR)):
    print("  ", filename)