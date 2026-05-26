"""
Inference script for Israeli Sign Language recognition.

Usage:
    python predict.py --video path/to/video.mp4
    python predict.py --video path/to/video.mp4 --top-k 5
    python predict.py --skeleton path/to/skeleton_N.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from dataset import load_skeleton_json, NUM_JOINTS
from model import build_model


def parse_args():
    parser = argparse.ArgumentParser(description="Predict sign from video or skeleton JSON")
    parser.add_argument("--video", type=str, default=None, help="Path to input video file")
    parser.add_argument("--skeleton", type=str, default=None, help="Path to normalized skeleton JSON")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pt",
                        help="Path to model checkpoint")
    parser.add_argument("--mapping", type=str, default="checkpoints/gloss_mapping.json",
                        help="Path to gloss mapping JSON")
    parser.add_argument("--max-len", type=int, default=150, help="Max sequence length")
    parser.add_argument("--top-k", type=int, default=5, help="Show top-K predictions")
    return parser.parse_args()


def extract_skeleton_from_video(video_path):
    """Extract normalized skeleton from a video using MediaPipe."""
    from extract_skeleton_dataset import extract_video_to_json
    import tempfile
    import os

    with tempfile.TemporaryDirectory() as tmpdir:
        raw_data, norm_data = extract_video_to_json(
            input_video_path=video_path,
            output_dir=tmpdir,
        )
        # norm_data is the normalized JSON dict
        # Save temporarily and load with our standard loader
        tmp_json = os.path.join(tmpdir, "temp_N.json")
        with open(tmp_json, "w", encoding="utf-8") as f:
            json.dump(norm_data, f)
        skeleton = load_skeleton_json(tmp_json)
    return skeleton


def extract_skeleton_from_video_direct(video_path):
    """Extract skeleton directly, returning (T, V, 2) numpy array."""
    from extract_skeleton_dataset import (
        extract_pose_raw, extract_face_raw, extract_hands_raw,
        build_normalization_context, normalize_landmarks,
    )
    import cv2
    import mediapipe as mp

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    mp_hands = mp.solutions.hands
    mp_pose = mp.solutions.pose
    mp_face_mesh = mp.solutions.face_mesh

    frames = []

    with mp_hands.Hands(
        static_image_mode=False, max_num_hands=2,
        min_detection_confidence=0.6, min_tracking_confidence=0.6,
    ) as hands, mp_pose.Pose(
        static_image_mode=False,
        min_detection_confidence=0.6, min_tracking_confidence=0.6,
    ) as pose, mp_face_mesh.FaceMesh(
        static_image_mode=False, max_num_faces=1,
        min_detection_confidence=0.6, min_tracking_confidence=0.6,
    ) as face_mesh:

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pose_results = pose.process(rgb)
            hand_results = hands.process(rgb)
            face_results = face_mesh.process(rgb)

            pose_pts, _ = extract_pose_raw(pose_results)
            face_pts = extract_face_raw(face_results)
            left_pts, right_pts, _, _ = extract_hands_raw(hand_results)
            ctx = build_normalization_context(pose_results)

            norm_left = normalize_landmarks(left_pts, ctx)
            norm_right = normalize_landmarks(right_pts, ctx)
            norm_face = normalize_landmarks(face_pts, ctx)
            norm_pose = normalize_landmarks(pose_pts, ctx)

            frame_joints = np.zeros((NUM_JOINTS, 2), dtype=np.float32)
            # leftHand 0-20
            for pt in norm_left:
                idx = pt["index"]
                if idx < 21:
                    frame_joints[idx, 0] = pt["x"]
                    frame_joints[idx, 1] = pt["y"]
            # rightHand 21-41
            for pt in norm_right:
                idx = pt["index"]
                if idx < 21:
                    frame_joints[21 + idx, 0] = pt["x"]
                    frame_joints[21 + idx, 1] = pt["y"]
            # face 42-54
            for i, pt in enumerate(norm_face):
                if i < 13:
                    frame_joints[42 + i, 0] = pt["x"]
                    frame_joints[42 + i, 1] = pt["y"]
            # pose 55-68
            for i, pt in enumerate(norm_pose):
                if i < 14:
                    frame_joints[55 + i, 0] = pt["x"]
                    frame_joints[55 + i, 1] = pt["y"]

            frames.append(frame_joints)

    cap.release()

    if not frames:
        raise RuntimeError("No frames extracted from video")

    return np.stack(frames, axis=0)  # (T, 69, 2)


def prepare_input(skeleton, max_len):
    """Pad/truncate skeleton to max_len and convert to tensor."""
    T = skeleton.shape[0]
    if T > max_len:
        skeleton = skeleton[:max_len]
    elif T < max_len:
        pad = np.zeros((max_len - T, skeleton.shape[1], skeleton.shape[2]), dtype=np.float32)
        skeleton = np.concatenate([skeleton, pad], axis=0)

    tensor = torch.from_numpy(skeleton).unsqueeze(0)  # (1, T, V, C)
    return tensor


def main():
    args = parse_args()

    if args.video is None and args.skeleton is None:
        print("ERROR: Provide either --video or --skeleton")
        sys.exit(1)

    # Load mapping
    mapping_path = Path(args.mapping)
    if not mapping_path.exists():
        print(f"ERROR: Mapping file not found: {mapping_path}")
        sys.exit(1)

    with open(mapping_path, "r", encoding="utf-8") as f:
        mapping = json.load(f)

    idx_to_gloss = {int(k): v for k, v in mapping["idx_to_gloss"].items()}
    gloss_hebrew = mapping.get("gloss_hebrew", {})
    num_classes = len(idx_to_gloss)

    # Load model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = build_model(num_classes, in_channels=2, device=device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print(f"Loaded checkpoint: {args.checkpoint} (epoch {checkpoint['epoch']}, val_acc={checkpoint.get('best_val_acc', 'N/A')})")

    # Get skeleton
    if args.skeleton:
        print(f"\nLoading skeleton from: {args.skeleton}")
        skeleton = load_skeleton_json(args.skeleton)
    else:
        print(f"\nExtracting skeleton from video: {args.video}")
        skeleton = extract_skeleton_from_video_direct(args.video)

    print(f"Skeleton shape: {skeleton.shape} ({skeleton.shape[0]} frames)")

    # Predict
    input_tensor = prepare_input(skeleton, args.max_len).to(device)

    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1)

    top_k = min(args.top_k, num_classes)
    top_probs, top_indices = torch.topk(probs, top_k, dim=1)

    print(f"\n{'='*50}")
    print(f"  Top-{top_k} Predictions")
    print(f"{'='*50}")
    for rank in range(top_k):
        idx = top_indices[0, rank].item()
        prob = top_probs[0, rank].item()
        gloss = idx_to_gloss[idx]
        hebrew = gloss_hebrew.get(gloss, "")
        bar = "█" * int(prob * 30)
        print(f"  {rank+1}. {gloss:20s} {hebrew:10s} {prob:6.2%}  {bar}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
