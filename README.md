# Card Fingerprint

Identify physical trading cards by their halftone screen angle — a single number set by the printing press that differs between print runs.

## The Idea

When a card is printed, the halftone screen (the dot grid used to reproduce images) is physically oriented at a specific angle. This angle is determined by the press setup — not the artwork, not the capture device. Same print run = same angle (±0.5°). Different print run = different angle (can differ by 10-60°).

One number identifies the print run. Two photos of the same card will match within 0.8°. Two cards from different print runs will be 30°+ apart.

## Pipeline

```
Raw photo
  │
  ├─ Step 1: Kanji Align
  │   Find kanji 郎 via multi-scale template matching (±20° rotation, 0.5×-2.0× scale)
  │   Align to canonical 1200×1200 frame (rotation + scale + translation corrected)
  │   Output: aligned.png
  │
  ├─ Step 2: Black Channel
  │   LAB color space: invert L (lightness) = black ink density
  │   Contrast stretch to 0-255
  │   Output: black.png
  │
  ├─ Step 3: Screen Angle (FFT)
  │   Apply Hann window → FFT → find dominant halftone frequency peak
  │   Angle = atan2(fy, fx) mod 90° (halftone rosettes have 90° symmetry)
  │   45° artifact filter: if top peak is ~45°, check for competing non-45° peak
  │   Output: angle (°), period (px), SNR, fft.png (visualization)
  │
  └─ Step 4: Kanji Morphology
      Crop kanji region from aligned image → extract print-level features
      Hu moments (shape), stroke width (plate geometry), ink density, aspect ratio
      NCC with rotational refinement for pairwise comparison
      Output: crop.png, morph features in result.json
```

## Dashboard

```
npm install && node server.cjs
→ http://localhost:3066
```

- **Drag-drop** card photos anywhere on the page
- **Process All** runs the full pipeline
- **Detail view** shows all 3 steps side by side for each image (aligned image, black channel, FFT visualization with peak marked)
- **Compare view** shows all pairwise angular distances

## Command Line

```bash
# Process all images in inbox/
python3 pipeline.py

# Compare existing results without reprocessing
python3 pipeline.py --compare
```

## Output Files

| File | Description |
|---|---|
| `<name>-aligned.png` | Step 1: aligned 1200×1200 image |
| `<name>-black.png` | Step 2: black ink density (grayscale) |
| `<name>-fft.png` | Step 3: FFT magnitude spectrum with peak marked |
| `<name>-crop.png` | Step 4: kanji crop (360×360) for NCC comparison |
| `<name>-result.json` | Full result: angle, period, SNR, morphology, per-step details |
| `comparison.json` | All pairwise: angular distance, NCC, Hu distance, stroke diff |

## Results

Tested on 6 photos of 2 physical cards (same artwork, different print runs):

| Image | Screen Angle | Card |
|---|---|---|
| 1a | 73.1° | Card 1 |
| 1b | 73.1° | Card 1 |
| 1c | 73.6° | Card 1 |
| 2a | 15.3° | Card 2 |
| 2b | 14.8° | Card 2 |
| 2c | 14.4° | Card 2 |

- **Same card:** 0.0° – 0.8° apart
- **Different card:** 30.8° – 32.1° apart
- **Gap:** 30° — no overlap
- **Suggested threshold:** ~15.8°

## Standalone Components

This pipeline bundles four standalone tools, each with its own repo and web demo:

| Component | Repo | What it does |
|---|---|---|
| Kanji Align | [axiemaid/kanji-align](https://github.com/axiemaid/kanji-align) | Find kanji 郎 → align to canonical frame |
| Black Channel | [axiemaid/black-channel](https://github.com/axiemaid/black-channel) | Extract black ink channel via LAB inversion |
| Screen Angle | [axiemaid/screen-angle](https://github.com/axiemaid/screen-angle) | FFT-based halftone screen angle detection |
| Kanji Morph | [axiemaid/kanji-morph](https://github.com/axiemaid/kanji-morph) | Print-level morphology: Hu moments, NCC, stroke stats |

Each can be used independently. This project combines them into one automated pipeline.

## How It Works — In Plain Terms

A halftone screen is a grid of dots. The grid is rotated to a specific angle on the press to avoid moiré patterns between color channels. That angle is a mechanical setting — it's not in the artwork file, it's in the physical printing process.

Every photo of the same card will show the same dot grid angle, because the dots are printed on the paper. It doesn't matter if you photograph with a phone, a microscope, or a scanner — the dots are there, and their grid angle doesn't change.

But if you compare two cards from different print runs (different press, different plate setup, different time), the screen angle will be different. That's the fingerprint.

The FFT finds the dominant grid frequency in the black channel. The angle of that frequency peak is the screen angle. No dot detection, no grid fitting, no ML — just signal processing.

## Dependencies

- Python 3
- OpenCV (`pip install opencv-python`)
- NumPy (`pip install numpy`)
- SciPy (`pip install scipy`)
- Node.js + Express (for dashboard only: `npm install`)

## License

MIT
