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
from morph import extract_morphology, compare_morphology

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

    # Step 5: Kanji morphology (Hu moments, stroke width, NCC crop)
    morph = extract_morphology(aligned, black_channel=black)
    if morph is not None:
        # Save kanji crop for NCC comparison
        cv2.imwrite(os.path.join(OUTPUT, f'{name}-crop.png'), morph['crop'].astype(np.uint8))
        result['steps']['4_morph'] = {
            'hu_moments': [round(h, 3) for h in morph['hu_moments']],
            'aspect': round(morph['aspect'], 3),
            'density': round(morph['density'], 3),
            'stroke_width': round(morph['stroke_width'], 1),
            'ink_mean': round(morph['ink_mean'], 1),
            'ink_cv': round(morph['ink_cv'], 3),
            'bbox': morph['bbox'],
        }
        result['morph'] = result['steps']['4_morph']
    else:
        result['steps']['4_morph'] = None

    result['success'] = True
    return result


def compare_results(results):
    """Pairwise comparison: screen angle distance + morphology (NCC, Hu distance)."""
    names = sorted(results.keys())
    pairs = []

    # Load morph crops for NCC
    crops = {}
    for n in names:
        crop_path = os.path.join(OUTPUT, f'{n}-crop.png')
        if os.path.exists(crop_path):
            img = cv2.imread(crop_path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                crops[n] = img.astype(np.float64)

    for i, a in enumerate(names):
        for b in names[i+1:]:
            entry = {'a': a, 'b': b}

            # Screen angle distance
            aa = results[a].get('screen_angle')
            ba = results[b].get('screen_angle')
            if aa is not None and ba is not None:
                entry['angle_a'] = aa
                entry['angle_b'] = ba
                entry['distance'] = round(angular_distance(aa, ba), 1)
            else:
                entry['angle_a'] = None
                entry['angle_b'] = None
                entry['distance'] = None

            # Morphology comparison
            ma = results[a].get('morph')
            mb = results[b].get('morph')
            if ma and mb:
                huA = np.array(ma.get('hu_moments', []))
                huB = np.array(mb.get('hu_moments', []))
                if len(huA) == len(huB) and len(huA) > 0:
                    entry['hu_distance'] = round(float(np.sqrt(np.sum((huA - huB)**2))), 3)
                else:
                    entry['hu_distance'] = None
                entry['stroke_diff'] = round(abs(ma.get('stroke_width', 0) - mb.get('stroke_width', 0)), 1)
                entry['density_diff'] = round(abs(ma.get('density', 0) - mb.get('density', 0)), 3)
            else:
                entry['hu_distance'] = None
                entry['stroke_diff'] = None
                entry['density_diff'] = None

            # NCC (needs crop images)
            if a in crops and b in crops:
                from morph import best_ncc
                ncc, best_angle = best_ncc(crops[a], crops[b], angle_range=2.0, angle_step=0.1)
                entry['ncc'] = round(ncc, 3)
                entry['ncc_angle'] = round(best_angle, 2)
            else:
                entry['ncc'] = None
                entry['ncc_angle'] = None

            pairs.append(entry)

    # Sort by NCC descending (most similar first), fallback to angle distance
    pairs.sort(key=lambda x: -(x['ncc'] if x['ncc'] is not None else -1))

    angles = {n: results[n].get('screen_angle') for n in names if results[n].get('screen_angle') is not None}
    morphs = {n: results[n].get('morph') for n in names if results[n].get('morph') is not None}
    return {'angles': angles, 'morphs': morphs, 'pairs': pairs, 'count': len(names)}


def process_aligned(aligned, name):
    """Re-run steps 2-4 from an existing aligned image. Returns result dict."""
    result = {'name': name, 'success': False, 'steps': {}}

    black = extract_black(aligned)
    cv2.imwrite(os.path.join(OUTPUT, f'{name}-black.png'), black)
    result['steps']['2_black'] = {
        'mean': round(float(black.mean()), 1),
        'std': round(float(black.std()), 1),
    }

    sa, fft_viz = extract_screen_angle(black, viz=True)
    cv2.imwrite(os.path.join(OUTPUT, f'{name}-fft.png'), fft_viz)
    result['steps']['3_angle'] = sa
    result['screen_angle'] = sa['angle']
    result['period'] = sa['period']
    result['snr'] = sa['snr']

    morph = extract_morphology(aligned, black_channel=black)
    if morph is not None:
        cv2.imwrite(os.path.join(OUTPUT, f'{name}-crop.png'), morph['crop'].astype(np.uint8))
        result['steps']['4_morph'] = {
            'hu_moments': [round(h, 3) for h in morph['hu_moments']],
            'aspect': round(morph['aspect'], 3),
            'density': round(morph['density'], 3),
            'stroke_width': round(morph['stroke_width'], 1),
            'ink_mean': round(morph['ink_mean'], 1),
            'ink_cv': round(morph['ink_cv'], 3),
            'bbox': morph['bbox'],
        }
        result['morph'] = result['steps']['4_morph']
    else:
        result['steps']['4_morph'] = None

    result['success'] = True
    return result


def print_result(r):
    if r['success']:
        s = r['steps']
        print(f"  {r['name']}:")
        a = s.get('1_align')
        if a:
            print(f"    align:  conf={a['confidence']:.3f} angle={a['angle']:.1f}°")
        b = s.get('2_black', {})
        print(f"    black:  mean={b.get('mean','?')} std={b.get('std','?')}")
        print(f"    angle:  {r['screen_angle']:.1f}°  period={r['period']:.1f}px  snr={r['snr']:.1f}")
        m = s.get('4_morph')
        if m:
            print(f"    morph:  stroke={m['stroke_width']:.1f}px density={m['density']:.3f} aspect={m['aspect']:.3f}")
        else:
            print(f"    morph:  (not available)")
    else:
        print(f"  {r['name']}: FAILED at step {r.get('step','?')} — {r.get('error','unknown')}")
    print()


def main():
    parser = argparse.ArgumentParser(description='Card fingerprint pipeline')
    parser.add_argument('--compare', action='store_true', help='Only compare existing results')
    parser.add_argument('--reprocess', action='store_true', help='Re-run black+angle+morph from existing aligned images')
    args = parser.parse_args()

    os.makedirs(OUTPUT, exist_ok=True)

    if not args.compare:
        if args.reprocess:
            aligned_files = [f for f in os.listdir(OUTPUT) if f.endswith('-aligned.png')]
            if aligned_files:
                print(f"Reprocessing {len(aligned_files)} aligned image(s)...\n")
                for fname in sorted(aligned_files):
                    name = fname.replace('-aligned.png', '')
                    aligned = cv2.imread(os.path.join(OUTPUT, fname))
                    if aligned is None:
                        print(f"  {name}: cannot read aligned image\n")
                        continue
                    r = process_aligned(aligned, name)
                    with open(os.path.join(OUTPUT, f'{name}-result.json'), 'w') as f:
                        json.dump(r, f, indent=2)
                    print_result(r)
            else:
                print("No aligned images found in output/")
        else:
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
                    print_result(r)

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

        print(f"\nPairwise comparisons:")
        for p in report['pairs']:
            ncc_str = f"ncc={p['ncc']:.3f}" if p.get('ncc') is not None else "ncc=N/A"
            ang_str = f"{p['distance']:.1f}°" if p.get('distance') is not None else "angle=N/A"
            hu_str = f"hu={p['hu_distance']:.3f}" if p.get('hu_distance') is not None else "hu=N/A"
            print(f"  {p['a']} vs {p['b']}: {ang_str}  {ncc_str}  {hu_str}")


if __name__ == '__main__':
    main()
