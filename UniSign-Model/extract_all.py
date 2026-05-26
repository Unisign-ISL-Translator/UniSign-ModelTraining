"""
Batch skeleton extraction: processes all videos in UniSign-Dataset
and saves normalized skeleton JSONs into Skeleton-JSON/normalized/<gloss>/
"""
import csv
import sys
from datetime import datetime
from pathlib import Path

from extract_skeleton_dataset import extract_video_to_json

DATASET_DIR = Path(__file__).resolve().parent.parent / "UniSign-Dataset"
OUTPUT_BASE = Path(__file__).resolve().parent.parent / "Skeleton-JSON"
RAW_DIR = OUTPUT_BASE / "raw"
NORM_DIR = OUTPUT_BASE / "normalized"
STATUS_CSV = OUTPUT_BASE / "extraction_status.csv"


def collect_videos():
    """Collect all video files (.mp4, .mov) grouped by gloss folder."""
    videos = []
    for gloss_dir in sorted(DATASET_DIR.iterdir()):
        if not gloss_dir.is_dir():
            continue
        gloss = gloss_dir.name
        for ext in ("*.mp4", "*.mov", "*.MP4", "*.MOV"):
            for video in sorted(gloss_dir.glob(ext)):
                videos.append((gloss, video))
    return videos


def already_processed(gloss, video_name):
    """Check if normalized JSON already exists."""
    norm_path = NORM_DIR / gloss / f"{video_name}_N.json"
    return norm_path.exists()


def main():
    videos = collect_videos()
    total = len(videos)
    print(f"Found {total} videos across {len(set(g for g, _ in videos))} glosses")

    OUTPUT_BASE.mkdir(parents=True, exist_ok=True)

    # Open CSV for appending status
    csv_exists = STATUS_CSV.exists()
    csv_file = open(STATUS_CSV, "a", newline="", encoding="utf-8")
    writer = csv.writer(csv_file)
    if not csv_exists:
        writer.writerow(["timestamp", "index", "total", "video", "status",
                         "raw_json", "normalized_json", "error"])

    processed = 0
    skipped = 0
    errors = 0

    for idx, (gloss, video_path) in enumerate(videos, 1):
        video_name = video_path.stem

        if already_processed(gloss, video_name):
            skipped += 1
            print(f"[{idx}/{total}] SKIP (exists): {gloss}/{video_path.name}")
            continue

        raw_out = RAW_DIR / gloss
        norm_out = NORM_DIR / gloss
        raw_out.mkdir(parents=True, exist_ok=True)
        norm_out.mkdir(parents=True, exist_ok=True)

        try:
            result = extract_video_to_json(
                input_video_path=str(video_path),
                output_dir=str(raw_out),
            )
            # The extraction script saves with fixed names; rename to per-video names
            raw_src = raw_out / "keypoints_raw_mediapipe.json"
            norm_src = raw_out / "keypoints_normalized.json"

            raw_dst = raw_out / f"{video_name}_R.json"
            norm_dst = norm_out / f"{video_name}_N.json"

            if raw_src.exists():
                raw_src.rename(raw_dst)
            if norm_src.exists():
                norm_src.rename(norm_dst)

            rel_video = f"{gloss}\\{video_path.name}"
            rel_raw = f"raw\\{gloss}\\{video_name}_R.json"
            rel_norm = f"normalized\\{gloss}\\{video_name}_N.json"

            writer.writerow([datetime.utcnow().isoformat() + "Z", idx, total,
                             rel_video, "processed", rel_raw, rel_norm, ""])
            csv_file.flush()
            processed += 1
            print(f"[{idx}/{total}] OK: {gloss}/{video_path.name} ({result['frames']} frames)")

        except Exception as e:
            errors += 1
            rel_video = f"{gloss}\\{video_path.name}"
            writer.writerow([datetime.utcnow().isoformat() + "Z", idx, total,
                             rel_video, "error", "", "", str(e)])
            csv_file.flush()
            print(f"[{idx}/{total}] ERROR: {gloss}/{video_path.name} - {e}", file=sys.stderr)

    csv_file.close()
    print(f"\nDone: {processed} processed, {skipped} skipped, {errors} errors")


if __name__ == "__main__":
    main()
