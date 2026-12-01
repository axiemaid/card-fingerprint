#!/usr/bin/env python3
"""
Kanji Morphology — extract print-level morphological features from the kanji 郎.

Input: aligned 1200×1200 image (from kanji-align)
Output: morphology fingerprint (NCC similarity + Hu moments + stroke stats)

The kanji is printed with solid ink. Its physical appearance depends on:
- Plate condition (wear, sharpness)
- Ink spread (viscosity, pressure, paper absorption)
- Plate geometry (stroke proportions, character shape)

These are print-run properties, not capture properties.

Features extracted:
1. Normalized cross-correlation (NCC) — direct image similarity between two crops
2. Hu moments — shape descriptors invariant to translation/rotation/scale
3. Stroke width (distance transform)
4. Ink density and uniformity

Usage:
    python3 morph.py <aligned.png> [--output morph.json]
"""

import numpy as np
import cv2
import json
import os

# Kanji region in the 1200×1200 aligned image (kanji centered at 600,600, width ~400px)
KANJI_Y0, KANJI_Y1 = 420, 780
KANJI_X0, KANJI_X1 = 420, 780


def extract_morphology(aligned_bgr, black_channel=None):
    """
    Extract morphological features from the kanji region of an aligned image.

    Args:
        aligned_bgr: (1200, 1200, 3) BGR — aligned card image
        black_channel: optional (1200, 1200) — pre-extracted black channel

    Returns:
        dict with features:
            hu_moments: 7 Hu moment shape descriptors (log scale)
            stroke_width: median stroke width in pixels
            density: ink density in kanji bounding box
            ink_uniformity: coefficient of variation of ink intensity
            crop: the kanji crop (for NCC comparison)
    """
    if black_channel is None:
        # Extract black channel inline
        rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB).astype(np.float64)
        lab = cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float64)
        black = 255.0 - lab[:, :, 0]
        lo, hi = np.percentile(black, [1, 99])
        if hi - lo > 1:
            black = np.clip((black - lo) / (hi - lo) * 255.0, 0, 255)
        black = black.astype(np.uint8)
    else:
        black = black_channel

    # Crop kanji region
    crop = black[KANJI_Y0:KANJI_Y1, KANJI_X0:KANJI_X1]

    # Threshold to isolate ink
    _, binary = cv2.threshold(crop, 128, 255, cv2.THRESH_BINARY)

    # Find largest contour (main kanji body)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    m = cv2.moments(largest)
    hu = cv2.HuMoments(m).flatten()
    hu_log = (-np.sign(hu) * np.log10(np.abs(hu) + 1e-10)).tolist()

    # Bounding box
    ys, xs = np.where(binary > 0)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    cw, ch = x1 - x0, y1 - y0
    aspect = float(cw) / float(ch) if ch > 0 else 0.0

    roi = binary[y0:y1, x0:x1]
    density = float(np.count_nonzero(roi)) / float(roi.size) if roi.size > 0 else 0.0

    # Stroke width via distance transform
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    ink_dists = dist[binary > 0]
    stroke_width = float(2 * np.median(ink_dists)) if len(ink_dists) > 0 else 0.0

    # Ink uniformity
    ink_vals = crop[binary > 0]
    ink_mean = float(ink_vals.mean()) if len(ink_vals) > 0 else 0.0
    ink_std = float(ink_vals.std()) if len(ink_vals) > 0 else 0.0
    ink_cv = ink_std / (ink_mean + 1e-8)

    return {
        'hu_moments': hu_log,
        'aspect': aspect,
        'density': density,
        'stroke_width': stroke_width,
        'ink_mean': ink_mean,
        'ink_cv': ink_cv,
        'crop': crop.astype(np.float64),  # for NCC comparison
        'binary': binary,
        'bbox': [int(x0), int(y0), int(x1), int(y1)],
    }


def _ncc(a, b):
    """Single NCC computation between two equal-shaped float arrays."""
    na = (a - a.mean()) / (a.std() + 1e-8)
    nb = (b - b.mean()) / (b.std() + 1e-8)
    return float(np.mean(na * nb))


def best_ncc(a, b, angle_range=2.0, angle_step=0.1):
    """
    NCC with rotational refinement.

    Rotates image B across -angle_range to +angle_range in angle_step increments,
    returns the highest NCC found and the best angle.

    Args:
        a, b: (H, W) float64 grayscale images
        angle_range: max rotation to try in degrees (±)
        angle_step: rotation increment in degrees

    Returns:
        (best_ncc, best_angle)
    """
    if a.shape != b.shape:
        h = min(a.shape[0], b.shape[0])
        w = min(a.shape[1], b.shape[1])
        a = cv2.resize(a, (w, h))
        b = cv2.resize(b, (w, h))

    h, w = b.shape
    best_val = -2.0
    best_angle = 0.0

    # Try 0° first (most common case)
    val = _ncc(a, b)
    if val > best_val:
        best_val = val
        best_angle = 0.0

    # Try rotations
    angles = np.arange(-angle_range, angle_range + angle_step, angle_step)
    for angle in angles:
        if angle == 0.0:
            continue
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        b_rot = cv2.warpAffine(b, M, (w, h), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)
        val = _ncc(a, b_rot)
        if val > best_val:
            best_val = val
            best_angle = angle

    return best_val, best_angle


def compare_morphology(feat_a, feat_b):
    """
    Compare two morphology feature sets.

    Args:
        feat_a, feat_b: dicts from extract_morphology

    Returns:
        {
            'ncc': float — best NCC after rotational refinement (-1 to 1)
            'best_angle': float — rotation that maximized NCC (degrees)
            'ncc_raw': float — NCC without rotation refinement
            'hu_distance': float — Euclidean distance between Hu moment vectors
            'stroke_width_diff': float
            'density_diff': float
        }
    """
    a = feat_a['crop']
    b = feat_b['crop']

    # Raw NCC (no rotation)
    ncc_raw = _ncc(a, b)

    # Best NCC with rotational refinement
    ncc_best, best_angle = best_ncc(a, b, angle_range=2.0, angle_step=0.1)

    # Hu moment distance
    hu_a = np.array(feat_a['hu_moments'])
    hu_b = np.array(feat_b['hu_moments'])
    hu_dist = float(np.sqrt(np.sum((hu_a - hu_b) ** 2)))

    return {
        'ncc': ncc_best,
        'best_angle': best_angle,
        'ncc_raw': ncc_raw,
        'hu_distance': hu_dist,
        'stroke_width_diff': abs(feat_a['stroke_width'] - feat_b['stroke_width']),
        'density_diff': abs(feat_a['density'] - feat_b['density']),
    }


if __name__ == '__main__':
    import sys

    if len(sys.argv) < 2:
        print("Usage: python3 morph.py <aligned.png> [--output morph.json]")
        sys.exit(1)

    inp = sys.argv[1]
    img = cv2.imread(inp)
    if img is None:
        print(f"Error: cannot read {inp}")
        sys.exit(1)

    feat = extract_morphology(img)
    if feat is None:
        print("Error: no kanji found in crop region")
        sys.exit(1)

    # Don't save crop/binary in JSON
    out_feat = {k: v for k, v in feat.items() if k not in ('crop', 'binary')}
    out_feat['hu_moments'] = [round(h, 3) for h in out_feat['hu_moments']]

    print(f"Hu moments (log): {['%.3f' % h for h in feat['hu_moments'][:4]]}")
    print(f"Aspect ratio:     {feat['aspect']:.3f}")
    print(f"Density:          {feat['density']:.3f}")
    print(f"Stroke width:     {feat['stroke_width']:.1f}px")
    print(f"Ink mean/CV:      {feat['ink_mean']:.1f} / {feat['ink_cv']:.3f}")

    out = None
    for i, a in enumerate(sys.argv):
        if a == '--output' and i + 1 < len(sys.argv):
            out = sys.argv[i + 1]
    if not out:
        out = os.path.splitext(inp)[0] + '-morph.json'

    with open(out, 'w') as f:
        json.dump(out_feat, f, indent=2)
    print(f"Saved: {out}")
