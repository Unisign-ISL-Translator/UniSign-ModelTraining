import argparse
import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp


POSE_INDICES = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24]
FACE_INDICES = [0, 1, 4, 10, 33, 61, 133, 152, 263, 291, 362, 13, 14]
HAND_INDICES = list(range(21))


@dataclass
class NormContext:
    root_xy: tuple[float, float]
    shoulder_width: float
    shoulder_angle_deg: float
    orientation_flip: float


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract raw and normalized 2D skeleton JSON from video."
    )
    parser.add_argument(
        "--input",
        default="test2.mp4",
        help="Input video path. Default: test2.mp4",
    )
    parser.add_argument(
        "--output-dir",
        default=".",
        help="Output directory for JSON files. Default: current folder",
    )
    parser.add_argument(
        "--max-hands",
        type=int,
        default=2,
        help="Maximum number of hands to detect. Default: 2",
    )
    parser.add_argument(
        "--max-faces",
        type=int,
        default=1,
        help="Maximum number of faces to detect. Default: 1",
    )
    parser.add_argument(
        "--min-detection-confidence",
        type=float,
        default=0.6,
        help="Minimum detection confidence. Default: 0.6",
    )
    parser.add_argument(
        "--min-tracking-confidence",
        type=float,
        default=0.6,
        help="Minimum tracking confidence. Default: 0.6",
    )
    return parser.parse_args()


def find_landmark(landmarks, index):
    for point in landmarks:
        if point["index"] == index:
            return point
    return None


def point_distance_xy(a, b):
    dx = float(a["x"]) - float(b["x"])
    dy = float(a["y"]) - float(b["y"])
    return math.sqrt(dx * dx + dy * dy)


def build_hand_assignment_debug(pose_points, left_hand_points, right_hand_points):
    """Debug-only pose-side assignment that does not modify the exported hand buckets."""
    left_wrist = find_landmark(pose_points, 15)
    right_wrist = find_landmark(pose_points, 16)
    left_root = find_landmark(left_hand_points, 0) if left_hand_points else None
    right_root = find_landmark(right_hand_points, 0) if right_hand_points else None

    out = {
        "left": {
            "raw_label": "left" if left_hand_points else None,
            "matched_pose_side": None,
            "matched_pose_wrist_index": None,
        },
        "right": {
            "raw_label": "right" if right_hand_points else None,
            "matched_pose_side": None,
            "matched_pose_wrist_index": None,
        },
    }

    candidates = []
    if left_root is not None and left_wrist is not None:
        candidates.append((point_distance_xy(left_root, left_wrist), "left", 15))
    if left_root is not None and right_wrist is not None:
        candidates.append((point_distance_xy(left_root, right_wrist), "left", 16))
    if right_root is not None and left_wrist is not None:
        candidates.append((point_distance_xy(right_root, left_wrist), "right", 15))
    if right_root is not None and right_wrist is not None:
        candidates.append((point_distance_xy(right_root, right_wrist), "right", 16))

    assigned_sides = set()
    for _, hand_side, wrist_index in sorted(candidates, key=lambda item: item[0]):
        if hand_side in assigned_sides:
            continue
        assigned_sides.add(hand_side)
        out[hand_side]["matched_pose_wrist_index"] = wrist_index
        out[hand_side]["matched_pose_side"] = "left" if wrist_index == 15 else "right"

    return out


def extract_pose_raw(pose_results):
    points = []
    visibility = []
    if not pose_results.pose_landmarks:
        return points, visibility

    all_pose = pose_results.pose_landmarks.landmark
    for idx in POSE_INDICES:
        lm = all_pose[idx]
        points.append(
            {
                "index": idx,
                "x": float(lm.x),
                "y": float(lm.y),
                "visibility": float(getattr(lm, "visibility", 0.0)),
            }
        )
        visibility.append(float(getattr(lm, "visibility", 0.0)))
    return points, visibility


def extract_face_raw(face_results):
    points = []
    if not face_results.multi_face_landmarks:
        return points

    face = face_results.multi_face_landmarks[0]
    for idx in FACE_INDICES:
        lm = face.landmark[idx]
        points.append({"index": idx, "x": float(lm.x), "y": float(lm.y)})
    return points


def extract_hands_raw(hand_results):
    left_points = []
    right_points = []
    left_score = None
    right_score = None

    if not hand_results.multi_hand_landmarks or not hand_results.multi_handedness:
        return left_points, right_points, left_score, right_score

    for hand_landmarks, handedness in zip(
        hand_results.multi_hand_landmarks,
        hand_results.multi_handedness,
    ):
        label = handedness.classification[0].label.lower()
        score = float(handedness.classification[0].score)

        hand_points = []
        for idx in HAND_INDICES:
            lm = hand_landmarks.landmark[idx]
            hand_points.append({"index": idx, "x": float(lm.x), "y": float(lm.y)})

        if label == "left":
            left_points = hand_points
            left_score = score
        elif label == "right":
            right_points = hand_points
            right_score = score

    return left_points, right_points, left_score, right_score


def build_normalization_context(pose_results):
    if not pose_results.pose_landmarks:
        return None

    pose = pose_results.pose_landmarks.landmark
    nose = pose[0]
    left_shoulder = pose[11]
    right_shoulder = pose[12]

    root_xy = (float(nose.x), float(nose.y))
    shoulder_width = math.hypot(
        left_shoulder.x - right_shoulder.x,
        left_shoulder.y - right_shoulder.y,
    )
    if shoulder_width < 1e-6:
        return None

    shoulder_angle = math.atan2(
        right_shoulder.y - left_shoulder.y,
        right_shoulder.x - left_shoulder.x,
    )
    cos_theta = math.cos(shoulder_angle)
    sin_theta = math.sin(shoulder_angle)

    left_dx = left_shoulder.x - root_xy[0]
    left_dy = left_shoulder.y - root_xy[1]
    right_dx = right_shoulder.x - root_xy[0]
    right_dy = right_shoulder.y - root_xy[1]

    left_rot_y = -left_dx * sin_theta + left_dy * cos_theta
    right_rot_y = -right_dx * sin_theta + right_dy * cos_theta
    shoulder_mid_rot_y = (left_rot_y + right_rot_y) * 0.5
    orientation_flip = -1.0 if shoulder_mid_rot_y < 0 else 1.0

    return NormContext(
        root_xy=root_xy,
        shoulder_width=float(shoulder_width),
        shoulder_angle_deg=float(math.degrees(shoulder_angle)),
        orientation_flip=float(orientation_flip),
    )


def normalize_xy(point_xy, root_xy, cos_theta, sin_theta, scale, orientation_flip):
    dx = point_xy[0] - root_xy[0]
    dy = point_xy[1] - root_xy[1]

    aligned_x = dx * cos_theta + dy * sin_theta
    aligned_y = -dx * sin_theta + dy * cos_theta

    return (
        float((aligned_x * orientation_flip) / scale),
        float((aligned_y * orientation_flip) / scale),
    )


def normalize_landmarks(raw_points, ctx):
    if not raw_points or ctx is None:
        return []

    angle_rad = math.radians(ctx.shoulder_angle_deg)
    cos_theta = math.cos(angle_rad)
    sin_theta = math.sin(angle_rad)

    out = []
    for p in raw_points:
        nx, ny = normalize_xy(
            (p["x"], p["y"]),
            ctx.root_xy,
            cos_theta,
            sin_theta,
            ctx.shoulder_width,
            ctx.orientation_flip,
        )
        out.append({"index": p["index"], "x": nx, "y": ny})
    return out


def avg_or_none(values):
    if not values:
        return None
    return float(sum(values) / len(values))


def find_landmark_xy(points, index):
    p = find_landmark(points, index)
    if p is None:
        return None
    return (float(p["x"]), float(p["y"]))


def build_hand_pose_diagnostics(pose_points, left_hand_points, right_hand_points):
    left_wrist = find_landmark_xy(pose_points, 15)
    right_wrist = find_landmark_xy(pose_points, 16)
    left_root = find_landmark_xy(left_hand_points, 0)
    right_root = find_landmark_xy(right_hand_points, 0)

    out = {
        "leftHandRootToWrist": None,
        "rightHandRootToWrist": None,
        "handsRootPair": None,
    }

    if left_root is not None and left_wrist is not None:
        ldx = left_root[0] - left_wrist[0]
        ldy = left_root[1] - left_wrist[1]
        out["leftHandRootToWrist"] = {
            "dx": float(ldx),
            "dy": float(ldy),
            "distXY": float(math.hypot(ldx, ldy)),
        }

    if right_root is not None and right_wrist is not None:
        rdx = right_root[0] - right_wrist[0]
        rdy = right_root[1] - right_wrist[1]
        out["rightHandRootToWrist"] = {
            "dx": float(rdx),
            "dy": float(rdy),
            "distXY": float(math.hypot(rdx, rdy)),
        }

    if left_root is not None and right_root is not None:
        hdx = left_root[0] - right_root[0]
        hdy = left_root[1] - right_root[1]
        out["handsRootPair"] = {
            "dx": float(hdx),
            "dy": float(hdy),
            "distXY": float(math.hypot(hdx, hdy)),
        }

    return out


def extract_video_to_json(
    input_video_path,
    output_dir,
    max_hands=2,
    max_faces=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6,
):
    input_path = Path(input_video_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Input video not found: {input_path}")

    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open input video: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 0
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    mp_hands = mp.solutions.hands
    mp_pose = mp.solutions.pose
    mp_face_mesh = mp.solutions.face_mesh

    raw_frames = []
    normalized_frames = []

    print(f"Processing video: {input_path}")

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=max_hands,
        min_detection_confidence=min_detection_confidence,
        min_tracking_confidence=min_tracking_confidence,
        model_complexity=1,
    ) as hands, mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=min_detection_confidence,
        min_tracking_confidence=min_tracking_confidence,
    ) as pose, mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=max_faces,
        refine_landmarks=True,
        min_detection_confidence=min_detection_confidence,
        min_tracking_confidence=min_tracking_confidence,
    ) as face_mesh:
        frame_index = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            hand_results = hands.process(rgb)
            pose_results = pose.process(rgb)
            face_results = face_mesh.process(rgb)
            rgb.flags.writeable = True

            pose_raw, pose_visibility = extract_pose_raw(pose_results)
            face_raw = extract_face_raw(face_results)
            left_hand_raw, right_hand_raw, left_score, right_score = extract_hands_raw(hand_results)

            norm_ctx = build_normalization_context(pose_results)
            pose_norm = normalize_landmarks(pose_raw, norm_ctx)
            face_norm = normalize_landmarks(face_raw, norm_ctx)
            left_hand_norm = normalize_landmarks(left_hand_raw, norm_ctx)
            right_hand_norm = normalize_landmarks(right_hand_raw, norm_ctx)

            timestamp_sec = float(frame_index / fps)

            raw_frames.append(
                {
                    "frameIndex": frame_index,
                    "timestampSec": timestamp_sec,
                    "pose": pose_raw,
                    "face": face_raw,
                    "leftHand": left_hand_raw,
                    "rightHand": right_hand_raw,
                    "quality": {
                        "poseVisibleAvg": avg_or_none(pose_visibility),
                        "leftHandScore": left_score,
                        "rightHandScore": right_score,
                        "diagnostics": build_hand_pose_diagnostics(
                            pose_raw,
                            left_hand_raw,
                            right_hand_raw,
                        ),
                    },
                }
            )

            normalized_frames.append(
                {
                    "frameIndex": frame_index,
                    "timestampSec": timestamp_sec,
                    "pose": pose_norm,
                    "face": face_norm,
                    "leftHand": left_hand_norm,
                    "rightHand": right_hand_norm,
                    "meta": {
                        "rootName": "nose",
                        "rootIndex": 0,
                        "shoulderScale": None if norm_ctx is None else norm_ctx.shoulder_width,
                        "shoulderAngleDeg": None if norm_ctx is None else norm_ctx.shoulder_angle_deg,
                        "orientationFlip": None if norm_ctx is None else norm_ctx.orientation_flip,
                        "handsMeta": build_hand_assignment_debug(
                            pose_raw,
                            left_hand_raw,
                            right_hand_raw,
                        ),
                        "diagnostics": build_hand_pose_diagnostics(
                            pose_norm,
                            left_hand_norm,
                            right_hand_norm,
                        ),
                    },
                }
            )

            frame_index += 1
            if frame_index % 100 == 0:
                print(f"Processed {frame_index} frames...")

    cap.release()

    common_metadata = {
        "version": "2.0-xy-only",
        "generatedAt": datetime.utcnow().isoformat() + "Z",
        "sourceVideo": str(input_path),
        "video": {
            "fps": float(fps),
            "frameCount": frame_count,
            "width": width,
            "height": height,
        },
        "landmarkSets": {
            "pose": POSE_INDICES,
            "face": FACE_INDICES,
            "hand": HAND_INDICES,
        },
        "notes": {
            "handsIncludeFingers": True,
            "faceUsesBasicSubset": True,
            "poseUsesUpperBodySubset": True,
            "zDroppedForTraining": True,
        },
        "mediapipe": {
            "maxHands": max_hands,
            "maxFaces": max_faces,
            "minDetectionConfidence": min_detection_confidence,
            "minTrackingConfidence": min_tracking_confidence,
            "modelComplexity": 1,
        },
    }

    raw_payload = {
        "metadata": {
            **common_metadata,
            "space": "MediaPipe image space",
            "units": "normalized image coordinates (x,y)",
        },
        "frames": raw_frames,
    }
    normalized_payload = {
        "metadata": {
            **common_metadata,
            "space": "Root-relative normalized space",
            "normalization": "nose root + shoulder rotation + shoulder width scale",
            "units": "shoulder-width units (x,y)",
        },
        "frames": normalized_frames,
    }

    raw_path = output_dir_path / "keypoints_raw_mediapipe.json"
    norm_path = output_dir_path / "keypoints_normalized.json"

    raw_path.write_text(json.dumps(raw_payload, indent=2), encoding="utf-8")
    norm_path.write_text(json.dumps(normalized_payload, indent=2), encoding="utf-8")

    print(f"Saved: {raw_path}")
    print(f"Saved: {norm_path}")

    return {
        "raw": raw_path,
        "normalized": norm_path,
        "frames": len(raw_frames),
    }


def main():
    args = parse_args()
    extract_video_to_json(
        input_video_path=args.input,
        output_dir=args.output_dir,
        max_hands=args.max_hands,
        max_faces=args.max_faces,
        min_detection_confidence=args.min_detection_confidence,
        min_tracking_confidence=args.min_tracking_confidence,
    )


if __name__ == "__main__":
    main()
