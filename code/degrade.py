"""Image-level factor interventions on sRGB uint8 images.

imaging   : exposure/tone + linear motion blur + signal-dependent (Poisson-Gaussian-like) noise
light_mask: mask saturated light sources (and halo) in real night; random area-matched control
"""
import numpy as np
import cv2


def motion_kernel(length, angle_deg):
    L = max(int(round(length)), 1)
    k = np.zeros((L * 2 + 1, L * 2 + 1), np.float32)
    c = L
    a = np.deg2rad(angle_deg)
    for t in np.linspace(-L / 2, L / 2, 4 * L + 1):
        x, y = int(round(c + t * np.cos(a))), int(round(c + t * np.sin(a)))
        k[y, x] = 1
    return k / k.sum()


def srgb_to_lin(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def imaging(img, rng, blur_px=0.0, shot=0.0, read=0.0, blur_angle=None):
    """img uint8 HxWx3 sRGB. blur_px: motion blur length (px at 1408 res).
    Noise in linear space: var = shot * I + read^2, then back to sRGB, 8-bit quantised."""
    x = img.astype(np.float32) / 255.0
    lin = srgb_to_lin(x)
    if blur_px > 0.5:
        ang = rng.uniform(0, 180) if blur_angle is None else blur_angle
        lin = cv2.filter2D(lin, -1, motion_kernel(blur_px, ang), borderType=cv2.BORDER_REFLECT)
    if shot > 0 or read > 0:
        var = shot * np.clip(lin, 0, None) + read ** 2
        lin = lin + rng.standard_normal(lin.shape).astype(np.float32) * np.sqrt(var)
    out = lin_to_srgb(lin)
    return (out * 255).round().clip(0, 255).astype(np.uint8)


def imaging_calibrated(img, rng, blur_vec=(0.0, 0.0), exposure=1.0, shot=0.0, read=0.0, jpeg_q=None,
                       full_res=1408):
    """Calibrated imaging factor.
    blur_vec : (dx, dy) motion blur displacement in px at 1408 res (from IMU x exposure time)
    exposure : multiplicative gain in linear space (<1 darkens, mimics the night exposure ceiling)
    shot/read: Poisson-Gaussian noise in linear units, applied AFTER exposure so that dark
               images are noisier relative to signal, as with a high-gain sensor
    jpeg_q   : re-encode as JPEG at this quality (real frames are JPEG)."""
    x = img.astype(np.float32) / 255.0
    lin = srgb_to_lin(x)
    L = float(np.hypot(*blur_vec)) * img.shape[0] / 1408.0
    if L > 0.5:
        ang = float(np.degrees(np.arctan2(blur_vec[1], blur_vec[0])))
        lin = cv2.filter2D(lin, -1, motion_kernel(L, ang), borderType=cv2.BORDER_REFLECT)
    lin = lin * exposure
    if shot > 0 or read > 0:
        # noise is defined at full resolution; area-downsampling by k divides its variance by k^2
        k2 = (full_res / img.shape[0]) ** 2
        var = (shot * np.clip(lin, 0, None) + read ** 2) / k2
        lin = lin + rng.standard_normal(lin.shape).astype(np.float32) * np.sqrt(var)
    out = (lin_to_srgb(lin) * 255).round().clip(0, 255).astype(np.uint8)
    if jpeg_q:
        ok, buf = cv2.imencode(".jpg", out[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_q)])
        out = cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1]
    return out


def light_mask(img, thresh=240, dilate=25):
    """Binary mask of light sources: near-saturated pixels, dilated to cover halos."""
    v = img.max(axis=2)
    m = (v >= thresh).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    keep = np.zeros_like(m)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= 20:
            keep[lab == i] = 1
    if dilate > 0:
        keep = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate, dilate)))
    return keep.astype(bool)


def random_mask_like(mask, rng, valid=None):
    """Area-matched control: same connected-component blobs, shifted to random positions."""
    H, W = mask.shape
    out = np.zeros_like(mask)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    for i in range(1, n):
        x, y, w, h = stats[i, :4]
        blob = lab[y:y + h, x:x + w] == i
        nx, ny = rng.integers(0, W - w + 1), rng.integers(0, H - h + 1)
        out[ny:ny + h, nx:nx + w] |= blob
    if valid is not None:
        out &= valid
    return out


def apply_mask(img, mask, fill=None):
    out = img.copy()
    if fill is None:
        fill = np.median(img.reshape(-1, 3), axis=0).astype(np.uint8)
    out[mask] = fill
    return out


def valid_region(img):
    """undistorted_all_valid images have black borders; valid = not pure black."""
    return img.max(axis=2) > 0


def brighten(img, gain):
    """Inverse of the exposure step: linear-space gain (>1), clipped."""
    lin = srgb_to_lin(img.astype(np.float32) / 255.0) * gain
    return (lin_to_srgb(lin) * 255).round().clip(0, 255).astype(np.uint8)


def denoise(img, h=None):
    """Non-local means on the brightened image; h scales with the estimated noise level."""
    if h is None:
        g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
        K = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
        sigma = np.median(np.abs(cv2.filter2D(g, -1, K))) * np.sqrt(np.pi / 2) / 6.0
        h = float(np.clip(1.5 * sigma, 3, 25))
    return cv2.fastNlMeansDenoisingColored(img, None, h, h, 5, 11)
