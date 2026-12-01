#!/usr/bin/env python3
"""
Card Fingerprint Pipeline — automated card identification.

Raw photo → kanji align → black channel → screen angle → fingerprint.

Steps:
1. Find kanji 郎 → align to 1200×1200 canonical frame (align.py from kanji-align)
2. Extract black channel via LAB inversion
3. FFT → dominant halftone peak → screen angle (mod 90°)
4. Result: one number that identifies the print run

Usage:
    python3 pipeline.py                # process all inbox images
    python3 pipeline.py --compare      # compare existing results
"""

import sys, os, json, argparse
import numpy as np, cv2

# Import from bundled modules
from align import find_kanji, align_to_reference
from screen import extract_screen_angle, angular_distance

ROOT = os.path.dirname(os.path.abspath(__file__))
INBOX = os.path.join(ROOT, 'inbox')
OUTPUT = os.path.join(ROOT, 'output')
TEMPLATES = os.path.join(ROOT, 'templates')


def extract_black(aligned_bgr):
    """LAB inversion: L channel inverted = ink density. Contrast stretch."""
    rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB).astype(np.float64)
    lab = cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float64)
    black = 255.0 - lab[:, :, 0]
    lo, hi = np.percentile(black, [1, 99])
    if hi - lo > 1:
        black = np.clip((black - lo) / (hi - lo) * 255.0, 0, 255)
    return black.astype(np.uint8)


def process_image(img_path, name):
    """Full pipeline: photo → angle. Returns result dict, saves intermediate images."""
    img = cv2.imread(img_path)
    if img is None:
        return {'name': name, 'success': False, 'error': 'cannot read', 'step': 0}

    h, w = img.shape[:2]
    result = {'name': name, 'success': False, 'image_size': [w, h], 'steps': {}}

    # Step 1: Find kanji
    bbox, angle, scale, conf, method = find_kanji(img, TEMPLATES)
    if bbox is None:
        result['error'] = f'kanji not found (conf={conf:.3f})'
        result['step'] = 1
        return result

    x1, y1, x2, y2 = bbox
    result['steps']['1_align'] = {
        'bbox': [x1, y1, x2, y2],
        'angle': round(angle, 2),
        'scale': scale,
        'confidence': round(conf, 4),
        'method': method,
    }

    # Step 2: Align to canonical frame
    aligned = align_to_reference(img, bbox, angle, 400, 1200)
    cv2.imwrite(os.path.join(OUTPUT, f'{name}-aligned.png'), aligned)

    # Step 3: Extract black channel
    black = extract_black(aligned)
    cv2.imwrite(os.path.join(OUTPUT, f'{name}-black.png'), black)
    result['steps']['2_black'] = {
        'mean': round(float(black.mean()), 1),
        'std': round(float(black.std()), 1),
    }

    # Step 4: Screen angle via FFT
    sa, fft_viz = extract_screen_angle(black, viz=True)
    cv2.imwrite(os.path.join(OUTPUT, f'{name}-fft.png'), fft_viz)
    result['steps']['3_angle'] = sa
    result['screen_angle'] = sa['angle']
    result['period'] = sa['period']
    result['snr'] = sa['snr']
    result['success'] = True

    return result


def compare_results(results):
    """Pairwise angular distances between all successful results."""
    names = sorted(results.keys())
    pairs = []
    for i, a in enumerate(names):
        for b in names[i+1:]:
            aa = results[a].get('screen_angle')
            ba = results[b].get('screen_angle')
            if aa is None or ba is None:
                continue
            dist = angular_distance(aa, ba)
            pairs.append({'a': a, 'b': b, 'angle_a': aa, 'angle_b': ba,
                          'distance': round(dist, 1)})
    pairs.sort(key=lambda x: x['distance'])

    angles = {n: results[n].get('screen_angle') for n in names if results[n].get('screen_angle') is not None}
    return {'angles': angles, 'pairs': pairs, 'count': len(names)}


def main():
    parser = argparse.ArgumentParser(description='Card fingerprint pipeline')
    parser.add_argument('--compare', action='store_true', help='Only compare existing results')
    args = parser.parse_args()

    os.makedirs(OUTPUT, exist_ok=True)
    results = {}

    if not args.compare:
        exts = ('.jpg', '.jpeg', '.png', '.heic', '.HEIC', '.JPG', '.JPEG', '.PNG')
        files = [f for f in os.listdir(INBOX) if f.endswith(exts) and not f.startswith('.')]
        if files:
            print(f"Processing {len(files)} image(s)...\n")
            seen = set()
            for fname in sorted(files):
                fpath = os.path.join(INBOX, fname)
                if fname.lower().endswith('.heic'):
                    conv = os.path.join(INBOX, fname.rsplit('.', 1)[0] + '.jpg')
                    os.system(f'/usr/bin/sips -s format jpeg "{fpath}" --out "{conv}" 2>/dev/null')
                    fpath, fname = conv, os.path.basename(conv)
                name = os.path.splitext(fname)[0]
                if name in seen:
                    continue
                seen.add(name)

                r = process_image(fpath, name)
                with open(os.path.join(OUTPUT, f'{name}-result.json'), 'w') as f:
                    json.dump(r, f, indent=2)

                if r['success']:
                    s = r['steps']
                    print(f"  {name}:")
                    print(f"    align:  conf={s['1_align']['confidence']:.3f} angle={s['1_align']['angle']:.1f}°")
                    print(f"    black:  mean={s['2_black']['mean']:.1f} std={s['2_black']['std']:.1f}")
                    print(f"    angle:  {r['screen_angle']:.1f}°  period={r['period']:.1f}px  snr={r['snr']:.1f}")
                else:
                    print(f"  {name}: FAILED at step {r['step']} — {r['error']}")
                print()

    # Load all results
    results = {}
    for f in os.listdir(OUTPUT):
        if f.endswith('-result.json'):
            d = json.load(open(os.path.join(OUTPUT, f)))
            results[d['name']] = d

    # Compare
    if len(results) >= 2:
        report = compare_results(results)
        with open(os.path.join(OUTPUT, 'comparison.json'), 'w') as f:
            json.dump(report, f, indent=2, default=str)

        print(f"{'Image':<20} {'Angle':>8}")
        print("-" * 30)
        for name, angle in sorted(report['angles'].items()):
            print(f"{name:<20} {angle:>7.1f}°")

        print(f"\nPairwise distances:")
        for p in report['pairs']:
            print(f"  {p['a']} vs {p['b']}: {p['distance']:.1f}°")


if __name__ == '__main__':
    main()
