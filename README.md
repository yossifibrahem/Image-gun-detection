# Image Gun Detection

An experimental computer-vision project that classifies images as containing a gun or not. The detector uses a classical image-processing pipeline rather than a trained deep-learning model:

1. Resize and median-filter each image.
2. Segment colors with K-means clustering.
3. Clean candidate regions with morphological operations.
4. Find Harris corners and compute FREAK descriptors.
5. Match those descriptors against reference gun images.
6. Report classification metrics on gun and non-gun test sets.

> [!IMPORTANT]
> This is a prototype intended for learning and experimentation. Its color and feature-matching heuristics are not reliable enough for security, surveillance, law-enforcement, or other safety-critical use.

## Repository structure

```text
.
├── Images/          # Reference images used to build the gun descriptor database
├── test_gun/        # Positive evaluation images
├── test_no gun/     # Negative evaluation images
├── gun_detector.py  # Primary detector and evaluation script
└── detector.py      # Alternative implementation of the same pipeline
```

## Requirements

- Python 3.9 or newer
- A desktop environment if you run `gun_detector.py` unchanged, because it opens OpenCV debug windows

Install the Python dependencies in a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy opencv-contrib-python scikit-learn matplotlib
```

`opencv-contrib-python` is recommended because FREAK is provided through OpenCV's `xfeatures2d` module. `gun_detector.py` falls back to ORB when FREAK is unavailable, while `detector.py` requires FREAK.

## Dataset layout

Populate the three image directories before running the project:

- `Images/`: reference images containing guns.
- `test_gun/`: test images expected to contain a gun.
- `test_no gun/`: test images expected not to contain a gun.

Supported formats are primarily `.png`, `.jpg`, and `.jpeg`. Keep the directory name `test_no gun` unchanged unless you also update the path in the scripts.

## Usage

Run the primary implementation from the repository root:

```bash
python gun_detector.py
```

The script builds a descriptor database from `Images/`, classifies a sample image with visual debugging enabled, and then evaluates all images in the two test directories. Press a key while an OpenCV window is focused to advance past each blocking preview.

To run without debug windows, change the sample classification call near the bottom of `gun_detector.py` from:

```python
classify_image_as_gun(sample_test_image_path, gun_descriptors_db, debug=True)
```

to:

```python
classify_image_as_gun(sample_test_image_path, gun_descriptors_db, debug=False)
```

You can also try the alternative implementation:

```bash
python detector.py
```

It loads reference features, evaluates both test sets, and prints aggregate results without displaying intermediate windows by default.

## Output

During evaluation, the scripts print classification results and metrics such as:

- Accuracy
- True positives and false positives
- True negatives and false negatives
- Recall (true-positive rate)
- False-positive rate
- Precision (`detector.py`)

Because K-means initialization is random, results can vary slightly between runs.

## Configuration

Detection behavior can be tuned through constants near the top of each script. The most relevant settings in `gun_detector.py` are:

| Setting | Default | Purpose |
| --- | ---: | --- |
| `RESIZE_DIM` | `(400, 300)` | Processing resolution |
| `KMEANS_CLUSTERS` | `3` | Number of color clusters |
| `MIN_CONTOUR_AREA` | `1500` | Minimum candidate-region area |
| `SSD_RATIO_THRESHOLD` | `0.7` | Lowe ratio-test threshold |
| `MIN_MATCH_PERCENTAGE` | `50` | Minimum descriptor-match percentage for detection |

## Limitations

- The reference images act as a handcrafted feature database; this is not a learned, general-purpose object detector.
- Lighting, viewpoint, scale, occlusion, background colors, and image quality can strongly affect results.
- The dark-color assumptions used during segmentation can produce false positives and false negatives.
- FREAK is a binary descriptor, so Hamming distance is generally more appropriate than SSD. The two scripts explore both approaches.
- The small bundled test set is not sufficient to establish real-world accuracy.

For meaningful experimentation, use a larger, diverse, legally obtained dataset and keep training/reference images separate from evaluation images.
