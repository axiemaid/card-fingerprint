# Card Fingerprint

Automated card identification pipeline: raw photo → screen angle in one step.

## Pipeline

```
Raw photo → [Step 1] Find kanji 郎 → align 1200×1200
         → [Step 2] Extract black channel (LAB inversion)
         → [Step 3] FFT → screen angle (mod 90°)
         → Result: one number that identifies the print run
```

| Step | What happens | Output |
|---|---|---|
| 1. Kanji Align | Multi-scale template matching, rotation/scale/translation correction | Aligned 1200×1200 PNG |
| 2. Black Channel | LAB color space: invert L channel = ink density, contrast stretch | Grayscale black channel PNG |
| 3. Screen Angle | FFT of black channel → dominant halftone frequency peak → angle | Angle (°), period (px), FFT visualization |

## Why

The halftone screen angle is set by the printing press. Same card from same print run = same angle (±0.5°). Different print run = different angle (10-60° apart). One number identifies the print run.

## Usage

```bash
# Drop photos in inbox/, then:
python3 pipeline.py

# Or compare existing results:
python3 pipeline.py --compare
```

## Dashboard

```bash
npm install && node server.cjs
# → http://localhost:3066
```

Drag-drop photos anywhere on the page. Click **Process All**. Each image shows all 3 pipeline steps side by side. Switch to **Compare** tab for pairwise distances.

## Output Files (per image)

| File | Description |
|---|---|
| `<name>-aligned.png` | Step 1: aligned 1200×1200 |
| `<name>-black.png` | Step 2: black channel |
| `<name>-fft.png` | Step 3: FFT visualization with peak marked |
| `<name>-result.json` | Full result (angle, period, SNR, step details) |
| `comparison.json` | All pairwise angular distances |

## Dependencies

- Python 3, OpenCV, NumPy, SciPy
- Node.js + Express (for dashboard only)

## Components

This pipeline bundles three standalone tools:

- [kanji-align](https://github.com/axiemaid/kanji-align) — alignment
- [black-channel](https://github.com/axiemaid/black-channel) — black extraction
- [screen-angle](https://github.com/axiemaid/screen-angle) — FFT angle detection

## License

MIT
