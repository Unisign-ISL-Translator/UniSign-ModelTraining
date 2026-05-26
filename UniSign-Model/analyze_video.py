"""
Video analysis script for sign language recognition.

Processes a video frame-by-frame:
1. Extracts skeleton from every frame using MediaPipe
2. Runs the STGCN model using a sliding window on every frame
3. Saves ALL predictions to CSV for later analysis (frame, top-5, confidence)

Usage:
    python analyze_video.py --video path/to/video.mp4
    python analyze_video.py --video path/to/video.mp4 --output results/
    python analyze_video.py --video path/to/video.mp4 --window 90 --stride 1
"""
import argparse
import csv
import json
import math
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
import mediapipe as mp

from model import build_model

# Same indices as extraction scripts
POSE_INDICES = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24]
FACE_INDICES = [0, 1, 4, 10, 33, 61, 133, 152, 263, 291, 362, 13, 14]
HAND_INDICES = list(range(21))


def parse_args():
    parser = argparse.ArgumentParser(description="Analyze video for ISL recognition")
    parser.add_argument("--video", type=str, required=True, help="Path to input video")
    parser.add_argument("--model", type=str, default="checkpoints/best_model.pt",
                        help="Path to trained model checkpoint")
    parser.add_argument("--mapping", type=str, default="checkpoints/gloss_mapping.json",
                        help="Path to gloss mapping JSON")
    parser.add_argument("--output", type=str, default="analysis_output",
                        help="Output directory for CSV and summary")
    parser.add_argument("--window", type=int, default=90,
                        help="Sliding window size (frames)")
    parser.add_argument("--stride", type=int, default=1,
                        help="Run prediction every N frames (1 = every frame)")
    parser.add_argument("--max-len", type=int, default=150,
                        help="Max sequence length for model (must match training)")
    parser.add_argument("--top-k", type=int, default=5,
                        help="Save top-K predictions per frame")
    return parser.parse_args()


def normalize_frame(pose_landmarks, face_landmarks, left_hand_landmarks, right_hand_landmarks):
    """Normalize a single frame's landmarks. Returns (69, 2) array or None."""
    if pose_landmarks is None:
        return None

    all_pose = pose_landmarks.landmark

    nose = all_pose[0]
    left_shoulder = all_pose[11]
    right_shoulder = all_pose[12]

    root_x, root_y = float(nose.x), float(nose.y)
    shoulder_width = math.hypot(
        left_shoulder.x - right_shoulder.x,
        left_shoulder.y - right_shoulder.y,
    )

    if shoulder_width < 1e-6:
        return None

    dx = float(right_shoulder.x) - float(left_shoulder.x)
    dy = float(right_shoulder.y) - float(left_shoulder.y)
    angle = math.atan2(dy, dx)
    cos_a = math.cos(-angle)
    sin_a = math.sin(-angle)

    def normalize_point(x, y):
        nx = x - root_x
        ny = y - root_y
        rx = nx * cos_a - ny * sin_a
        ry = nx * sin_a + ny * cos_a
        return rx / shoulder_width, ry / shoulder_width

    frame_data = []

    # Left hand (21 joints)
    if left_hand_landmarks:
        for idx in HAND_INDICES:
            lm = left_hand_landmarks.landmark[idx]
            x, y = normalize_point(float(lm.x), float(lm.y))
            frame_data.append([x, y])
    else:
        frame_data.extend([[0.0, 0.0]] * 21)

    # Right hand (21 joints)
    if right_hand_landmarks:
        for idx in HAND_INDICES:
            lm = right_hand_landmarks.landmark[idx]
            x, y = normalize_point(float(lm.x), float(lm.y))
            frame_data.append([x, y])
    else:
        frame_data.extend([[0.0, 0.0]] * 21)

    # Face (13 joints)
    if face_landmarks:
        face_lms = face_landmarks.landmark
        for idx in FACE_INDICES:
            lm = face_lms[idx]
            x, y = normalize_point(float(lm.x), float(lm.y))
            frame_data.append([x, y])
    else:
        frame_data.extend([[0.0, 0.0]] * 13)

    # Pose (14 joints)
    for idx in POSE_INDICES:
        lm = all_pose[idx]
        x, y = normalize_point(float(lm.x), float(lm.y))
        frame_data.append([x, y])

    return np.array(frame_data, dtype=np.float32)


def load_model(model_path, mapping_path, device):
    """Load trained model and class mappings."""
    with open(mapping_path, "r", encoding="utf-8") as f:
        mapping = json.load(f)

    idx_to_gloss = {int(k): v for k, v in mapping["idx_to_gloss"].items()}
    gloss_hebrew = mapping.get("gloss_hebrew", {})
    num_classes = len(idx_to_gloss)

    model = build_model(num_classes, in_channels=2, device=device)
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(f"Loaded model: {model_path}")
    print(f"  Classes: {num_classes}")
    print(f"  Best val acc: {checkpoint.get('best_val_acc', 'N/A')}")

    return model, idx_to_gloss, gloss_hebrew


@torch.no_grad()
def predict_from_buffer(model, frames_buffer, max_len, device):
    """Run prediction on frame buffer.
    Returns list of (class_idx, confidence) tuples sorted by confidence.
    """
    if len(frames_buffer) < 5:
        return []

    skeleton = np.stack(frames_buffer, axis=0)  # (T, 69, 2)
    T = skeleton.shape[0]

    if T > max_len:
        skeleton = skeleton[-max_len:]
    elif T < max_len:
        pad = np.zeros((max_len - T, 69, 2), dtype=np.float32)
        skeleton = np.concatenate([skeleton, pad], axis=0)

    tensor = torch.from_numpy(skeleton).float().unsqueeze(0).to(device)  # (1, T, 69, 2)
    logits = model(tensor)
    probs = torch.softmax(logits, dim=1)[0]

    top_k_vals, top_k_idx = torch.topk(probs, min(10, len(probs)))
    results = [(idx.item(), val.item()) for idx, val in zip(top_k_idx, top_k_vals)]
    return results


def main():
    args = parse_args()

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load model
    model, idx_to_gloss, gloss_hebrew = load_model(args.model, args.mapping, device)

    # Open video
    video_path = Path(args.video)
    if not video_path.exists():
        print(f"ERROR: Video not found: {video_path}")
        return

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"ERROR: Could not open video: {video_path}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    duration = total_frames / fps if fps > 0 else 0

    print(f"\nVideo: {video_path.name}")
    print(f"  Frames: {total_frames}, FPS: {fps:.1f}, Duration: {duration:.1f}s")
    print(f"  Window: {args.window}, Stride: {args.stride}, Top-K: {args.top_k}")

    # Output setup
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    video_stem = video_path.stem
    csv_path = output_dir / f"{video_stem}_predictions.csv"
    summary_path = output_dir / f"{video_stem}_summary.json"

    # MediaPipe setup
    mp_hands = mp.solutions.hands
    mp_pose = mp.solutions.pose
    mp_face_mesh = mp.solutions.face_mesh

    # Process video
    frames_buffer = deque(maxlen=args.window)
    all_predictions = []
    frame_idx = 0
    skeleton_frames_extracted = 0

    print(f"\nProcessing video...")
    t0 = time.time()

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.4,
        model_complexity=1,
    ) as hands, mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.4,
    ) as pose, mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.4,
    ) as face_mesh:

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            # Process frame
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False

            hand_results = hands.process(rgb)
            pose_results = pose.process(rgb)
            face_results = face_mesh.process(rgb)

            # Get landmarks
            pose_lms = pose_results.pose_landmarks if pose_results.pose_landmarks else None

            left_hand_lms = None
            right_hand_lms = None
            if hand_results.multi_hand_landmarks and hand_results.multi_handedness:
                for hand_lms, handedness in zip(
                    hand_results.multi_hand_landmarks,
                    hand_results.multi_handedness,
                ):
                    label = handedness.classification[0].label.lower()
                    if label == "left":
                        left_hand_lms = hand_lms
                    elif label == "right":
                        right_hand_lms = hand_lms

            face_lms = None
            if face_results.multi_face_landmarks:
                face_lms = face_results.multi_face_landmarks[0]

            # Normalize and buffer
            norm_frame = normalize_frame(pose_lms, face_lms, left_hand_lms, right_hand_lms)
            if norm_frame is not None:
                frames_buffer.append(norm_frame)
                skeleton_frames_extracted += 1

            # Run prediction at stride intervals
            if frame_idx % args.stride == 0 and len(frames_buffer) >= 5:
                predictions = predict_from_buffer(model, list(frames_buffer), args.max_len, device)

                # Store prediction row
                row = {
                    "frame": frame_idx,
                    "time_sec": frame_idx / fps if fps > 0 else 0,
                    "buffer_size": len(frames_buffer),
                }
                for k in range(min(args.top_k, len(predictions))):
                    idx, conf = predictions[k]
                    gloss = idx_to_gloss.get(idx, f"class_{idx}")
                    hebrew = gloss_hebrew.get(gloss, gloss)
                    row[f"top{k+1}_gloss"] = gloss
                    row[f"top{k+1}_hebrew"] = hebrew
                    row[f"top{k+1}_conf"] = round(conf, 5)

                all_predictions.append(row)

            frame_idx += 1

            # Progress
            if frame_idx % 100 == 0:
                elapsed = time.time() - t0
                pct = frame_idx / total_frames * 100
                print(f"  Frame {frame_idx}/{total_frames} ({pct:.0f}%) - "
                      f"{elapsed:.1f}s elapsed - "
                      f"Skeletons: {skeleton_frames_extracted}")

    cap.release()
    elapsed = time.time() - t0
    print(f"\nProcessing complete: {frame_idx} frames in {elapsed:.1f}s "
          f"({frame_idx/elapsed:.1f} fps)")
    print(f"  Skeleton frames extracted: {skeleton_frames_extracted}/{frame_idx}")
    print(f"  Predictions generated: {len(all_predictions)}")

    # Write CSV
    if all_predictions:
        fieldnames = list(all_predictions[0].keys())
        # Ensure all rows have same fields
        all_fields = set()
        for row in all_predictions:
            all_fields.update(row.keys())
        fieldnames = sorted(all_fields, key=lambda x: (
            0 if x == "frame" else
            1 if x == "time_sec" else
            2 if x == "buffer_size" else
            3 + int(x.split("top")[1].split("_")[0]) * 10 + (0 if "gloss" in x else 1 if "hebrew" in x else 2)
            if x.startswith("top") else 100
        ))

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_predictions)
        print(f"\nPredictions saved to: {csv_path}")

    # Generate summary
    summary = {
        "video": str(video_path),
        "video_name": video_path.name,
        "total_frames": frame_idx,
        "fps": fps,
        "duration_sec": round(duration, 2),
        "skeleton_frames": skeleton_frames_extracted,
        "predictions_count": len(all_predictions),
        "window_size": args.window,
        "stride": args.stride,
        "processing_time_sec": round(elapsed, 2),
        "processing_fps": round(frame_idx / elapsed, 1),
    }

    # Aggregate: what was the most common top-1 prediction?
    if all_predictions:
        from collections import Counter
        top1_counts = Counter()
        top1_confs = {}
        for row in all_predictions:
            gloss = row.get("top1_gloss", "")
            conf = row.get("top1_conf", 0)
            if gloss:
                top1_counts[gloss] += 1
                if gloss not in top1_confs:
                    top1_confs[gloss] = []
                top1_confs[gloss].append(conf)

        # Overall winner
        if top1_counts:
            most_common = top1_counts.most_common(10)
            total_preds = sum(top1_counts.values())
            summary["top_predictions"] = []
            for gloss, count in most_common:
                avg_conf = sum(top1_confs[gloss]) / len(top1_confs[gloss])
                hebrew = gloss_hebrew.get(gloss, gloss)
                summary["top_predictions"].append({
                    "gloss": gloss,
                    "hebrew": hebrew,
                    "frame_count": count,
                    "percentage": round(count / total_preds * 100, 1),
                    "avg_confidence": round(avg_conf, 4),
                    "max_confidence": round(max(top1_confs[gloss]), 4),
                })

            winner = most_common[0]
            summary["final_prediction"] = {
                "gloss": winner[0],
                "hebrew": gloss_hebrew.get(winner[0], winner[0]),
                "frame_percentage": round(winner[1] / total_preds * 100, 1),
                "avg_confidence": round(sum(top1_confs[winner[0]]) / len(top1_confs[winner[0]]), 4),
            }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"Summary saved to: {summary_path}")

    # Print summary
    print(f"\n{'='*60}")
    print(f"ANALYSIS SUMMARY: {video_path.name}")
    print(f"{'='*60}")
    if "final_prediction" in summary:
        fp = summary["final_prediction"]
        print(f"  Final prediction: {fp['hebrew']} ({fp['gloss']})")
        print(f"  Confidence: {fp['avg_confidence']*100:.1f}% avg")
        print(f"  Appeared in: {fp['frame_percentage']:.1f}% of predictions")
    if "top_predictions" in summary:
        print(f"\n  Top predictions across all frames:")
        for i, tp in enumerate(summary["top_predictions"][:5]):
            print(f"    {i+1}. {tp['hebrew']} ({tp['gloss']}) - "
                  f"{tp['percentage']:.1f}% frames, "
                  f"avg conf: {tp['avg_confidence']*100:.1f}%, "
                  f"max conf: {tp['max_confidence']*100:.1f}%")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
