"""
Real-time sign language detection from webcam.

Opens the camera, extracts skeleton using MediaPipe in real-time,
and classifies the sign every N frames using the trained STGCN model.

Usage:
    python live_detect.py                           # Use default camera + model
    python live_detect.py --camera 1                # Use camera index 1
    python live_detect.py --model checkpoints/best_model.pt
    python live_detect.py --window 60               # Use 60-frame sliding window
    python live_detect.py --threshold 0.3           # Minimum confidence to show prediction

Controls:
    Q / ESC  - Quit
    R        - Reset buffer (clear accumulated frames)
    SPACE    - Pause/Resume detection
"""
import argparse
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

# Same indices as in extract_skeleton_dataset.py
POSE_INDICES = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24]
FACE_INDICES = [0, 1, 4, 10, 33, 61, 133, 152, 263, 291, 362, 13, 14]
HAND_INDICES = list(range(21))


def parse_args():
    parser = argparse.ArgumentParser(description="Real-time ISL detection from webcam")
    parser.add_argument("--camera", type=int, default=0, help="Camera index")
    parser.add_argument("--model", type=str, default="checkpoints/best_model.pt",
                        help="Path to trained model checkpoint")
    parser.add_argument("--mapping", type=str, default="checkpoints/gloss_mapping.json",
                        help="Path to gloss mapping JSON")
    parser.add_argument("--window", type=int, default=90,
                        help="Sliding window size (frames). Prediction uses last N frames.")
    parser.add_argument("--stride", type=int, default=15,
                        help="Run prediction every N frames")
    parser.add_argument("--threshold", type=float, default=0.25,
                        help="Minimum confidence to display prediction")
    parser.add_argument("--max-len", type=int, default=150,
                        help="Max sequence length for model input (must match training)")
    parser.add_argument("--top-k", type=int, default=3,
                        help="Show top-K predictions on screen")
    return parser.parse_args()


def normalize_frame(pose_landmarks, face_landmarks, left_hand_landmarks, right_hand_landmarks):
    """Normalize a single frame's landmarks relative to nose + shoulder width.
    Returns a (69, 2) numpy array or None if pose not detected.
    """
    if pose_landmarks is None:
        return None

    all_pose = pose_landmarks.landmark

    # Get nose and shoulders for normalization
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

    # Shoulder rotation
    dx = float(right_shoulder.x) - float(left_shoulder.x)
    dy = float(right_shoulder.y) - float(left_shoulder.y)
    angle = math.atan2(dy, dx)
    cos_a = math.cos(-angle)
    sin_a = math.sin(-angle)

    def normalize_point(x, y):
        # Translate to nose root
        nx = x - root_x
        ny = y - root_y
        # Rotate to align shoulders
        rx = nx * cos_a - ny * sin_a
        ry = nx * sin_a + ny * cos_a
        # Scale by shoulder width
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

    return np.array(frame_data, dtype=np.float32)  # (69, 2)


def load_model(model_path, mapping_path, device):
    """Load trained model and class mappings."""
    # Load mapping
    with open(mapping_path, "r", encoding="utf-8") as f:
        mapping = json.load(f)

    idx_to_gloss = {int(k): v for k, v in mapping["idx_to_gloss"].items()}
    gloss_hebrew = mapping.get("gloss_hebrew", {})
    num_classes = len(idx_to_gloss)

    # Load model
    model = build_model(num_classes, in_channels=2, device=device)
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(f"Loaded model: {model_path}")
    print(f"  Classes: {num_classes}")
    print(f"  Best val acc: {checkpoint.get('best_val_acc', 'N/A')}")

    return model, idx_to_gloss, gloss_hebrew


@torch.no_grad()
def predict_from_frames(model, frames_buffer, max_len, device):
    """Run prediction on accumulated frames.
    frames_buffer: list of (69, 2) numpy arrays
    Returns: list of (class_idx, confidence) tuples, sorted by confidence
    """
    if len(frames_buffer) < 5:
        return []

    # Stack frames: (T, 69, 2)
    skeleton = np.stack(frames_buffer, axis=0)
    T = skeleton.shape[0]

    # Pad or truncate to max_len
    if T > max_len:
        skeleton = skeleton[-max_len:]  # Take last max_len frames
    elif T < max_len:
        pad = np.zeros((max_len - T, 69, 2), dtype=np.float32)
        skeleton = np.concatenate([skeleton, pad], axis=0)

    # Convert to tensor: (1, T, V=69, C=2) — model expects (B, T, V, C)
    tensor = torch.from_numpy(skeleton).float()  # (T, 69, 2)
    tensor = tensor.unsqueeze(0)  # (1, T, 69, 2)
    tensor = tensor.to(device)

    logits = model(tensor)
    probs = torch.softmax(logits, dim=1)[0]

    # Get top predictions
    top_k_vals, top_k_idx = torch.topk(probs, min(5, len(probs)))
    results = [(idx.item(), val.item()) for idx, val in zip(top_k_idx, top_k_vals)]

    return results


def draw_predictions(frame, predictions, idx_to_gloss, gloss_hebrew, threshold, top_k):
    """Draw prediction results on the frame."""
    h, w = frame.shape[:2]

    # Semi-transparent background for text
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (400, 40 + top_k * 40), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    if not predictions or predictions[0][1] < threshold:
        cv2.putText(frame, "Detecting...", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
        return

    for i, (idx, conf) in enumerate(predictions[:top_k]):
        gloss = idx_to_gloss.get(idx, f"class_{idx}")
        hebrew = gloss_hebrew.get(gloss, gloss)

        # Color based on confidence
        if conf > 0.7:
            color = (0, 255, 0)  # Green - high confidence
        elif conf > 0.4:
            color = (0, 255, 255)  # Yellow - medium
        else:
            color = (0, 150, 255)  # Orange - low

        y_pos = 40 + i * 40
        text = f"{i+1}. {hebrew} ({gloss}) {conf*100:.1f}%"
        cv2.putText(frame, text, (20, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # Confidence bar
        bar_width = int(conf * 150)
        cv2.rectangle(frame, (320, y_pos - 15), (320 + bar_width, y_pos - 3), color, -1)


def draw_status(frame, buffer_len, window_size, paused, fps):
    """Draw status info on the frame."""
    h, w = frame.shape[:2]

    # Buffer indicator
    fill_ratio = min(1.0, buffer_len / window_size)
    bar_x, bar_y = w - 170, h - 30
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + 150, bar_y + 15), (50, 50, 50), -1)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + int(150 * fill_ratio), bar_y + 15), (0, 200, 0), -1)
    cv2.putText(frame, f"Buffer: {buffer_len}/{window_size}", (bar_x, bar_y - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

    # FPS
    cv2.putText(frame, f"FPS: {fps:.0f}", (w - 100, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    # Paused indicator
    if paused:
        cv2.putText(frame, "PAUSED", (w // 2 - 50, h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

    # Controls
    cv2.putText(frame, "Q:Quit  R:Reset  SPACE:Pause", (10, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)


def main():
    args = parse_args()

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load model
    model, idx_to_gloss, gloss_hebrew = load_model(args.model, args.mapping, device)

    # Open camera
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"ERROR: Could not open camera {args.camera}")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # MediaPipe setup
    mp_hands = mp.solutions.hands
    mp_pose = mp.solutions.pose
    mp_face_mesh = mp.solutions.face_mesh
    mp_drawing = mp.solutions.drawing_utils

    print(f"\nStarting live detection (window={args.window}, stride={args.stride})")
    print("Press Q to quit, R to reset, SPACE to pause\n")

    frames_buffer = deque(maxlen=args.window)
    predictions = []
    frame_count = 0
    paused = False
    fps = 0
    fps_start = time.time()
    fps_count = 0

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
        model_complexity=1,
    ) as hands, mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    ) as pose, mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    ) as face_mesh:

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            # Mirror for natural interaction
            frame = cv2.flip(frame, 1)

            # FPS calculation
            fps_count += 1
            if time.time() - fps_start >= 1.0:
                fps = fps_count / (time.time() - fps_start)
                fps_start = time.time()
                fps_count = 0

            if not paused:
                # Process frame with MediaPipe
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
                        # Mirror flipped: left/right are swapped
                        if label == "left":
                            right_hand_lms = hand_lms
                        elif label == "right":
                            left_hand_lms = hand_lms

                face_lms = None
                if face_results.multi_face_landmarks:
                    face_lms = face_results.multi_face_landmarks[0]

                # Normalize and add to buffer
                norm_frame = normalize_frame(pose_lms, face_lms, left_hand_lms, right_hand_lms)
                if norm_frame is not None:
                    frames_buffer.append(norm_frame)

                # Draw skeleton overlay
                if pose_lms:
                    mp_drawing.draw_landmarks(
                        frame, pose_lms, mp.solutions.pose.POSE_CONNECTIONS,
                        mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=1, circle_radius=2),
                        mp_drawing.DrawingSpec(color=(0, 200, 0), thickness=1),
                    )
                if hand_results.multi_hand_landmarks:
                    for hand_lms in hand_results.multi_hand_landmarks:
                        mp_drawing.draw_landmarks(
                            frame, hand_lms, mp.solutions.hands.HAND_CONNECTIONS,
                            mp_drawing.DrawingSpec(color=(255, 100, 0), thickness=1, circle_radius=2),
                            mp_drawing.DrawingSpec(color=(255, 150, 0), thickness=1),
                        )

                # Run prediction every N frames
                frame_count += 1
                if frame_count % args.stride == 0 and len(frames_buffer) >= 15:
                    predictions = predict_from_frames(
                        model, list(frames_buffer), args.max_len, device
                    )

            # Draw UI
            draw_predictions(frame, predictions, idx_to_gloss, gloss_hebrew, args.threshold, args.top_k)
            draw_status(frame, len(frames_buffer), args.window, paused, fps)

            cv2.imshow("ISL Live Detection", frame)

            # Key handling
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:  # Q or ESC
                break
            elif key == ord('r'):  # Reset
                frames_buffer.clear()
                predictions = []
                frame_count = 0
                print("Buffer reset")
            elif key == ord(' '):  # Pause
                paused = not paused
                print("Paused" if paused else "Resumed")

    cap.release()
    cv2.destroyAllWindows()
    print("\nDone.")


if __name__ == "__main__":
    main()
