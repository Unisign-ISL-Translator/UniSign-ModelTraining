"""
Synthetic data generation for skeleton-based sign language recognition.

Reads normalized skeleton JSONs from Skeleton-JSON/normalized/
and generates augmented variants in Skeleton-JSON/augmented/

Augmentations used (all preserve sign meaning):
  - Time warping (speed up / slow down segments)
  - Global speed variants (faster / slower playback)
  - Small random rotation of entire skeleton
  - Spatial jitter (Gaussian noise on joints)
  - Random scaling
  - Frame dropout (remove random frames)
  - Temporal shift (shift start/end)

NOT used (would corrupt sign meaning):
  - Left-right mirroring (signs are hand-specific)
  - Mixup / blending (would create nonsense signs)

Usage:
    python generate_synthetic.py                        # 10x augmentation
    python generate_synthetic.py --multiplier 20        # 20x augmentation
    python generate_synthetic.py --input-dir ../Skeleton-JSON/normalized --output-dir ../Skeleton-JSON/augmented
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import json
import math
import random
from pathlib import Path
import time

from joblib import cpu_count
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="Generate synthetic skeleton data (parallel)")
    parser.add_argument("--input-dir", type=str,
                        default=str(Path(__file__).resolve().parent.parent / "Skeleton-JSON" / "normalized"),
                        help="Input directory with normalized skeleton JSONs")
    parser.add_argument("--output-dir", type=str,
                        default=str(Path(__file__).resolve().parent.parent / "Skeleton-JSON" / "augmented"),
                        help="Output directory for augmented JSONs")
    parser.add_argument("--multiplier", type=int, default=10,
                        help="Number of synthetic variants per original sample")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--workers", type=int, default=0,
                        help="Number of parallel workers (0 = auto-detect, uses all cores - 1)")
    parser.add_argument("--include-originals", action="store_true", default=True,
                        help="Copy original files to output dir too")
    return parser.parse_args()


# ── Augmentation functions ──────────────────────────────────────────────────
# Each takes a list of frames (each frame is a dict with leftHand, rightHand, face, pose)
# and returns a new augmented list of frames.


def augment_global_speed(frames, speed_factor):
    """Change global playback speed by resampling frames.
    speed_factor > 1.0 = faster (fewer frames), < 1.0 = slower (more frames).
    """
    T = len(frames)
    if T < 3:
        return frames

    new_T = max(3, int(T / speed_factor))
    indices = np.linspace(0, T - 1, new_T)

    new_frames = []
    for idx in indices:
        # Nearest-neighbor frame selection
        i = int(round(idx))
        i = min(i, T - 1)
        new_frames.append(copy.deepcopy(frames[i]))

    return new_frames


def augment_time_warp(frames, num_segments=3, warp_strength=0.3):
    """Warp time non-uniformly: divide into segments, speed each up/down randomly."""
    T = len(frames)
    if T < num_segments * 2:
        return frames

    # Create non-uniform time mapping
    segment_len = T / num_segments
    source_indices = []

    for seg in range(num_segments):
        seg_start = seg * segment_len
        seg_end = (seg + 1) * segment_len
        seg_frames = int(seg_end - seg_start)

        # Random speed factor for this segment
        speed = 1.0 + random.uniform(-warp_strength, warp_strength)
        new_seg_frames = max(2, int(seg_frames / speed))

        seg_indices = np.linspace(seg_start, seg_end - 1, new_seg_frames)
        source_indices.extend(seg_indices)

    new_frames = []
    for idx in source_indices:
        i = int(round(idx))
        i = max(0, min(i, T - 1))
        new_frames.append(copy.deepcopy(frames[i]))

    return new_frames


def augment_frame_dropout(frames, drop_ratio=0.15):
    """Randomly drop a fraction of frames."""
    T = len(frames)
    if T < 5:
        return frames

    keep_n = max(3, int(T * (1.0 - drop_ratio)))
    indices = sorted(random.sample(range(T), keep_n))
    return [copy.deepcopy(frames[i]) for i in indices]


def augment_temporal_shift(frames, shift_ratio=0.1):
    """Shift the sequence: trim from start or end, pad with static frames."""
    T = len(frames)
    if T < 5:
        return frames

    shift = int(T * random.uniform(-shift_ratio, shift_ratio))

    if shift > 0:
        # Trim from start, pad end with last frame
        new_frames = [copy.deepcopy(f) for f in frames[shift:]]
        for _ in range(shift):
            new_frames.append(copy.deepcopy(frames[-1]))
    elif shift < 0:
        # Pad start with first frame, trim from end
        shift = abs(shift)
        new_frames = []
        for _ in range(shift):
            new_frames.append(copy.deepcopy(frames[0]))
        new_frames.extend(copy.deepcopy(f) for f in frames[:T - shift])
    else:
        new_frames = [copy.deepcopy(f) for f in frames]

    return new_frames


def _apply_to_all_joints(frame, func):
    """Apply a coordinate transform function to all joints in a frame."""
    new_frame = {}
    for part in ["leftHand", "rightHand", "face", "pose"]:
        points = frame.get(part, [])
        new_points = []
        for pt in points:
            x, y = pt["x"], pt["y"]
            nx, ny = func(x, y)
            new_pt = dict(pt)
            new_pt["x"] = nx
            new_pt["y"] = ny
            new_points.append(new_pt)
        new_frame[part] = new_points
    return new_frame


def augment_rotation(frames, max_angle_deg=8):
    """Rotate entire skeleton by a small random angle."""
    angle = random.uniform(-max_angle_deg, max_angle_deg)
    rad = math.radians(angle)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)

    def rotate(x, y):
        return (x * cos_a - y * sin_a, x * sin_a + y * cos_a)

    return [_apply_to_all_joints(copy.deepcopy(f), rotate) for f in frames]


def augment_scaling(frames, scale_range=(0.85, 1.15)):
    """Scale all joint coordinates uniformly."""
    scale = random.uniform(*scale_range)

    def scale_fn(x, y):
        return (x * scale, y * scale)

    return [_apply_to_all_joints(copy.deepcopy(f), scale_fn) for f in frames]


def augment_jitter(frames, std=0.015):
    """Add Gaussian noise to joint coordinates."""
    new_frames = []
    for frame in frames:
        def jitter(x, y):
            return (x + random.gauss(0, std), y + random.gauss(0, std))
        new_frames.append(_apply_to_all_joints(copy.deepcopy(frame), jitter))
    return new_frames


def augment_translate(frames, max_shift=0.05):
    """Translate entire skeleton by a small random offset."""
    dx = random.uniform(-max_shift, max_shift)
    dy = random.uniform(-max_shift, max_shift)

    def translate(x, y):
        return (x + dx, y + dy)

    return [_apply_to_all_joints(copy.deepcopy(f), translate) for f in frames]


def augment_joint_dropout(frames, drop_prob=0.05):
    """Randomly zero out individual joints (simulates occlusion)."""
    new_frames = []
    for frame in frames:
        new_frame = {}
        for part in ["leftHand", "rightHand", "face", "pose"]:
            points = frame.get(part, [])
            new_points = []
            for pt in points:
                new_pt = dict(pt)
                if random.random() < drop_prob:
                    new_pt["x"] = 0.0
                    new_pt["y"] = 0.0
                new_points.append(new_pt)
            new_frame[part] = new_points
        new_frames.append(new_frame)
    return new_frames


# ── Augmentation pipeline ──────────────────────────────────────────────────


def generate_one_variant(frames, variant_idx):
    """Generate one synthetic variant by applying a random combination of augmentations."""
    augmented = [copy.deepcopy(f) for f in frames]

    # Always apply some temporal augmentation
    temporal_choice = random.random()
    if temporal_choice < 0.3:
        speed = random.uniform(0.7, 1.4)
        augmented = augment_global_speed(augmented, speed)
    elif temporal_choice < 0.6:
        augmented = augment_time_warp(augmented, num_segments=random.randint(2, 4),
                                       warp_strength=random.uniform(0.15, 0.35))
    elif temporal_choice < 0.8:
        augmented = augment_frame_dropout(augmented, drop_ratio=random.uniform(0.05, 0.2))
    else:
        augmented = augment_temporal_shift(augmented, shift_ratio=random.uniform(0.05, 0.15))

    # Spatial augmentations (apply multiple with some probability)
    if random.random() < 0.6:
        augmented = augment_rotation(augmented, max_angle_deg=random.uniform(3, 10))

    if random.random() < 0.5:
        augmented = augment_scaling(augmented, scale_range=(0.85, 1.15))

    if random.random() < 0.7:
        augmented = augment_jitter(augmented, std=random.uniform(0.005, 0.02))

    if random.random() < 0.3:
        augmented = augment_translate(augmented, max_shift=random.uniform(0.02, 0.06))

    if random.random() < 0.2:
        augmented = augment_joint_dropout(augmented, drop_prob=random.uniform(0.02, 0.08))

    return augmented


# ── Worker function for parallel processing ─────────────────────────────────


def process_one_sample(args_tuple):
    """Process a single sample: copy original + generate all synthetic variants.
    This function runs in a separate process.
    """
    json_path_str, gloss, output_dir_str, multiplier, include_originals, seed_offset = args_tuple
    json_path = Path(json_path_str)
    output_dir = Path(output_dir_str)
    gloss_out_dir = output_dir / gloss
    gloss_out_dir.mkdir(parents=True, exist_ok=True)

    # Set unique random seed per sample for reproducibility
    random.seed(seed_offset)
    np.random.seed(seed_offset % (2**31))

    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        frames = data.get("frames", [])
    except Exception as e:
        return {"status": "error", "file": json_path.name, "error": str(e)}

    if len(frames) < 3:
        return {"status": "skip", "file": json_path.name}

    results = {"status": "ok", "originals": 0, "synthetic": 0}

    # Copy original
    if include_originals:
        orig_out = gloss_out_dir / json_path.name
        with open(orig_out, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        results["originals"] = 1

    # Generate synthetic variants
    stem = json_path.stem.replace("_N", "")
    for v in range(multiplier):
        try:
            aug_frames = generate_one_variant(frames, v)

            aug_data = {
                "gloss": data.get("gloss", gloss),
                "source": json_path.name,
                "synthetic": True,
                "augmentation_variant": v + 1,
                "num_frames": len(aug_frames),
                "frames": aug_frames,
            }
            out_name = f"{stem}_syn{v+1:02d}_N.json"
            out_path = gloss_out_dir / out_name
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(aug_data, f, ensure_ascii=False)
            results["synthetic"] += 1
        except Exception:
            pass  # Skip failed variants silently

    return results


def main():
    args = parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    if not input_dir.exists():
        print(f"ERROR: Input directory not found: {input_dir}")
        return

    # Determine number of workers
    num_workers = args.workers if args.workers > 0 else max(1, cpu_count() - 1)

    # Collect all samples (skip t07 takes and test files — reserved for validation)
    samples = []
    val_files = []
    for gloss_dir in sorted(input_dir.iterdir()):
        if not gloss_dir.is_dir():
            continue
        for json_file in sorted(gloss_dir.glob("*_N.json")):
            if "_t07_" in json_file.stem or "test" in json_file.stem.lower():
                val_files.append((json_file, gloss_dir.name))
                continue
            samples.append((json_file, gloss_dir.name))

    # Copy validation files (t07 + test) to output without augmentation
    import shutil
    for json_file, gloss in val_files:
        gloss_out_dir = output_dir / gloss
        gloss_out_dir.mkdir(parents=True, exist_ok=True)
        out_path = gloss_out_dir / json_file.name
        shutil.copy2(str(json_file), str(out_path))

    num_classes = len(set(s[1] for s in samples))
    print(f"Found {len(samples)} original samples across {num_classes} classes")
    print(f"Copied {len(val_files)} validation files (t07 + test) without augmentation")
    print(f"Generating {args.multiplier}x synthetic variants = {len(samples) * args.multiplier} new samples")
    print(f"Output: {output_dir}")
    print(f"Using {num_workers} parallel workers")
    print()

    # Prepare work items
    work_items = []
    for i, (json_path, gloss) in enumerate(samples):
        seed_offset = args.seed + i * 100  # Unique seed per sample
        work_items.append((str(json_path), gloss, str(output_dir),
                           args.multiplier, args.include_originals, seed_offset))

    # Process in parallel
    start_time = time.time()
    total_originals = 0
    total_synthetic = 0
    errors = 0
    completed = 0

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = {executor.submit(process_one_sample, item): item for item in work_items}

        for future in as_completed(futures):
            completed += 1
            result = future.result()

            if result["status"] == "ok":
                total_originals += result["originals"]
                total_synthetic += result["synthetic"]
            elif result["status"] == "error":
                errors += 1

            # Progress report every 50 samples
            if completed % 50 == 0 or completed == len(samples):
                elapsed = time.time() - start_time
                rate = completed / elapsed if elapsed > 0 else 0
                eta = (len(samples) - completed) / rate if rate > 0 else 0
                print(f"[{completed}/{len(samples)}] "
                      f"{total_originals} originals + {total_synthetic} synthetic | "
                      f"{rate:.1f} samples/sec | ETA: {eta:.0f}s")

    elapsed = time.time() - start_time
    print()
    print("=" * 60)
    print(f"Done in {elapsed:.1f}s!")
    print(f"  Originals copied: {total_originals}")
    print(f"  Synthetic generated: {total_synthetic}")
    print(f"  Total samples: {total_originals + total_synthetic}")
    print(f"  Errors: {errors}")
    print(f"  Workers used: {num_workers}")
    print(f"  Output: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
