import argparse
import math
import cv2
import mediapipe as mp


UPPER_BODY_POSE_LANDMARKS = {
    11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24
}

# Basic face points for cleaner visualization.
BASIC_FACE_LANDMARKS = {
    0,    # face mesh anchor / center nose area
    1,    # nose tip
    4,    # nose bridge
    10,   # forehead center
    33,   # left eye outer corner
    133,  # left eye inner corner
    263,  # right eye outer corner
    362,  # right eye inner corner
    61,   # mouth left corner
    291,  # mouth right corner
    13,   # upper lip center
    14,   # lower lip center
    152,  # chin center
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Detect upper-body, face, and hand skeletons from camera or video."
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Camera index or video file path. Default: 0",
    )
    parser.add_argument(
        "--max-hands",
        type=int,
        default=2,
        help="Maximum number of hands to detect. Default: 2",
    )
    parser.add_argument(
        "--min-detection-confidence",
        type=float,
        default=0.6,
        help="Minimum confidence for hand detection. Default: 0.6",
    )
    parser.add_argument(
        "--min-tracking-confidence",
        type=float,
        default=0.6,
        help="Minimum confidence for hand tracking. Default: 0.6",
    )
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help="Disable horizontal flip for the camera preview.",
    )
    parser.add_argument(
        "--max-faces",
        type=int,
        default=1,
        help="Maximum number of faces to detect. Default: 1",
    )
    return parser.parse_args()


def resolve_capture_source(source_value: str):
    if source_value.isdigit():
        return int(source_value)
    return source_value


def get_hand_color(hand_label: str):
    if hand_label.lower() == "right":
        return (0, 0, 255), "red"
    return (255, 180, 0), "orange"


def draw_landmark_indices(frame, hand_landmarks, handedness_label, color):
    height, width = frame.shape[:2]

    for index, landmark in enumerate(hand_landmarks.landmark):
        x = int(landmark.x * width)
        y = int(landmark.y * height)

        cv2.circle(frame, (x, y), 5, color, cv2.FILLED)
        cv2.putText(
            frame,
            str(index),
            (x + 6, y - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    wrist = hand_landmarks.landmark[0]
    wrist_x = int(wrist.x * width)
    wrist_y = int(wrist.y * height)

    cv2.putText(
        frame,
        handedness_label,
        (wrist_x - 20, wrist_y - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2,
        cv2.LINE_AA,
    )


def draw_upper_body_pose(frame, pose_landmarks, connections, color, thickness=2):
    height, width = frame.shape[:2]

    for start_index, end_index in connections:
        if start_index not in UPPER_BODY_POSE_LANDMARKS or end_index not in UPPER_BODY_POSE_LANDMARKS:
            continue

        start = pose_landmarks.landmark[start_index]
        end = pose_landmarks.landmark[end_index]
        start_point = (int(start.x * width), int(start.y * height))
        end_point = (int(end.x * width), int(end.y * height))
        cv2.line(frame, start_point, end_point, color, thickness, cv2.LINE_AA)

    for landmark_index in UPPER_BODY_POSE_LANDMARKS:
        landmark = pose_landmarks.landmark[landmark_index]
        point = (int(landmark.x * width), int(landmark.y * height))
        cv2.circle(frame, point, 5, color, cv2.FILLED, cv2.LINE_AA)


def draw_face_indices(frame, face_landmarks, color, show_indices=True):
    height, width = frame.shape[:2]

    for index in sorted(BASIC_FACE_LANDMARKS):
        landmark = face_landmarks.landmark[index]
        x = int(landmark.x * width)
        y = int(landmark.y * height)
        cv2.circle(frame, (x, y), 4, color, cv2.FILLED, cv2.LINE_AA)
        if show_indices:
            cv2.putText(
                frame,
                str(index),
                (x + 6, y - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                str(index),
                (x + 6, y - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 0, 0),
                1,
                cv2.LINE_AA,
            )


def connect_pose_hands_2d(frame, pose_landmarks, hand_results, color=(255, 255, 255), thickness=2):
    if pose_landmarks is None or not hand_results.multi_hand_landmarks:
        return

    height, width = frame.shape[:2]

    pose_wrist_points = []
    for pose_wrist_index in (15, 16):
        wrist = pose_landmarks.landmark[pose_wrist_index]
        pose_wrist_points.append((int(wrist.x * width), int(wrist.y * height)))

    hand_wrist_points = []
    for hand_landmarks in hand_results.multi_hand_landmarks:
        wrist = hand_landmarks.landmark[0]
        hand_wrist_points.append((int(wrist.x * width), int(wrist.y * height)))

    used_hand_indices = set()
    for pose_wrist_point in pose_wrist_points:
        best_hand_index = None
        best_distance_sq = None

        for hand_index, hand_wrist_point in enumerate(hand_wrist_points):
            if hand_index in used_hand_indices:
                continue
            dx = pose_wrist_point[0] - hand_wrist_point[0]
            dy = pose_wrist_point[1] - hand_wrist_point[1]
            distance_sq = dx * dx + dy * dy
            if best_distance_sq is None or distance_sq < best_distance_sq:
                best_distance_sq = distance_sq
                best_hand_index = hand_index

        if best_hand_index is not None:
            cv2.line(
                frame,
                pose_wrist_point,
                hand_wrist_points[best_hand_index],
                color,
                thickness,
                cv2.LINE_AA,
            )
            used_hand_indices.add(best_hand_index)


def normalize_point(point_xyz, root_xyz, cos_theta, sin_theta, scale, orientation_flip=1.0):
    dx = point_xyz[0] - root_xyz[0]
    dy = point_xyz[1] - root_xyz[1]
    dz = point_xyz[2] - root_xyz[2]

    # Rotate by -theta so shoulders become horizontally aligned.
    aligned_x = dx * cos_theta + dy * sin_theta
    aligned_y = -dx * sin_theta + dy * cos_theta

    return (
        (aligned_x * orientation_flip) / scale,
        (aligned_y * orientation_flip) / scale,
        dz / scale,
    )


def draw_depth_debug(frame, normalized_features):
    if normalized_features is None:
        return

    y = 58
    step = 24

    pose_points = normalized_features["pose"]
    left_hand = normalized_features["hands"]["left"]
    right_hand = normalized_features["hands"]["right"]

    lines = []
    if 15 in pose_points:
        lines.append(f"L wrist z: {pose_points[15][2]:+.3f}")
    if 16 in pose_points:
        lines.append(f"R wrist z: {pose_points[16][2]:+.3f}")
    if 8 in left_hand:
        lines.append(f"L index-tip z: {left_hand[8][2]:+.3f}")
    if 8 in right_hand:
        lines.append(f"R index-tip z: {right_hand[8][2]:+.3f}")

    for line in lines:
        cv2.putText(
            frame,
            line,
            (20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        y += step


def collect_tracking_xyz(pose_results, hand_results):
    info = {
        "head": None,
        "left_shoulder": None,
        "right_shoulder": None,
        "left_arm_wrist": None,
        "right_arm_wrist": None,
        "left_hand": None,
        "right_hand": None,
    }

    if pose_results.pose_landmarks:
        pose_landmarks = pose_results.pose_landmarks.landmark
        head = pose_landmarks[0]
        left_shoulder = pose_landmarks[11]
        right_shoulder = pose_landmarks[12]
        left_wrist = pose_landmarks[15]
        right_wrist = pose_landmarks[16]

        info["head"] = (head.x, head.y)
        info["left_shoulder"] = (left_shoulder.x, left_shoulder.y)
        info["right_shoulder"] = (right_shoulder.x, right_shoulder.y)
        info["left_arm_wrist"] = (left_wrist.x, left_wrist.y)
        info["right_arm_wrist"] = (right_wrist.x, right_wrist.y)

    if hand_results.multi_hand_landmarks and hand_results.multi_handedness:
        for hand_landmarks, handedness in zip(
            hand_results.multi_hand_landmarks,
            hand_results.multi_handedness,
        ):
            label = handedness.classification[0].label.lower()
            if label not in ("left", "right"):
                continue

            hand_anchor = hand_landmarks.landmark[9]
            info[f"{label}_hand"] = (hand_anchor.x, hand_anchor.y)

    return info


def draw_tracking_info_panel(panel, tracking_info):
    panel[:] = 0

    cv2.putText(
        panel,
        "Tracking XY (training)",
        (20, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (220, 220, 220),
        2,
        cv2.LINE_AA,
    )

    lines = [
        ("Head (nose)", tracking_info["head"]),
        ("Left shoulder", tracking_info["left_shoulder"]),
        ("Right shoulder", tracking_info["right_shoulder"]),
        ("Left arm wrist (pose)", tracking_info["left_arm_wrist"]),
        ("Right arm wrist (pose)", tracking_info["right_arm_wrist"]),
        ("Left hand (middle MCP)", tracking_info["left_hand"]),
        ("Right hand (middle MCP)", tracking_info["right_hand"]),
    ]

    y = 88
    for label, value in lines:
        if value is None:
            text = f"{label}: not detected"
            color = (0, 170, 255)
        else:
            text = f"{label}: x={value[0]:+.3f}  y={value[1]:+.3f}"
            color = (255, 255, 255)

        cv2.putText(
            panel,
            text,
            (20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            color,
            2,
            cv2.LINE_AA,
        )
        y += 38


def build_normalized_features(pose_results, hand_results, face_results):
    if not pose_results.pose_landmarks:
        return None

    pose_landmarks = pose_results.pose_landmarks.landmark
    nose = pose_landmarks[0]
    left_shoulder = pose_landmarks[11]
    right_shoulder = pose_landmarks[12]

    root_xyz = (nose.x, nose.y, nose.z)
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

    left_dx = left_shoulder.x - root_xyz[0]
    left_dy = left_shoulder.y - root_xyz[1]
    right_dx = right_shoulder.x - root_xyz[0]
    right_dy = right_shoulder.y - root_xyz[1]

    left_rot_y = -left_dx * sin_theta + left_dy * cos_theta
    right_rot_y = -right_dx * sin_theta + right_dy * cos_theta
    shoulder_mid_rot_y = (left_rot_y + right_rot_y) * 0.5

    # In image coordinates, shoulders should be below the nose (positive y).
    # If they end up above, the skeleton is inverted, so apply 180-degree flip.
    orientation_flip = -1.0 if shoulder_mid_rot_y < 0 else 1.0

    features = {
        "meta": {
            "root": root_xyz,
            "scale_shoulder_width": shoulder_width,
            "shoulder_angle_deg": math.degrees(shoulder_angle),
            "orientation_flip": orientation_flip,
        },
        "pose": {},
        "hands": {
            "left": {},
            "right": {},
        },
        "hands_meta": {
            "left": None,
            "right": None,
        },
        "face": {},
    }

    for index in sorted(UPPER_BODY_POSE_LANDMARKS):
        lm = pose_landmarks[index]
        features["pose"][index] = normalize_point(
            (lm.x, lm.y, lm.z),
            root_xyz,
            cos_theta,
            sin_theta,
            shoulder_width,
            orientation_flip,
        )

    if hand_results.multi_hand_landmarks and hand_results.multi_handedness:
        detected_hands = list(
            zip(hand_results.multi_hand_landmarks, hand_results.multi_handedness)
        )

        pose_wrist_points = {
            15: (pose_landmarks[15].x, pose_landmarks[15].y),
            16: (pose_landmarks[16].x, pose_landmarks[16].y),
        }
        hand_wrist_points = {
            hand_index: (
                hand_landmarks.landmark[0].x,
                hand_landmarks.landmark[0].y,
            )
            for hand_index, (hand_landmarks, _) in enumerate(detected_hands)
        }

        hand_to_pose_wrist = {}
        used_hand_indices = set()
        for pose_wrist_index in (15, 16):
            best_hand_index = None
            best_distance_sq = None
            pose_x, pose_y = pose_wrist_points[pose_wrist_index]

            for hand_index, (hand_x, hand_y) in hand_wrist_points.items():
                if hand_index in used_hand_indices:
                    continue

                dx = pose_x - hand_x
                dy = pose_y - hand_y
                distance_sq = dx * dx + dy * dy
                if best_distance_sq is None or distance_sq < best_distance_sq:
                    best_distance_sq = distance_sq
                    best_hand_index = hand_index

            if best_hand_index is not None:
                hand_to_pose_wrist[best_hand_index] = pose_wrist_index
                used_hand_indices.add(best_hand_index)

        for hand_index, (hand_landmarks, handedness) in enumerate(detected_hands):
            label = handedness.classification[0].label.lower()
            if label not in ("left", "right"):
                continue

            matched_pose_wrist_index = hand_to_pose_wrist.get(hand_index)
            target_side = label

            features["hands_meta"][target_side] = {
                "raw_label": label,
                "matched_pose_side": "left" if matched_pose_wrist_index == 15 else "right" if matched_pose_wrist_index == 16 else None,
                "matched_pose_wrist_index": matched_pose_wrist_index,
            }

            hand_wrist = hand_landmarks.landmark[0]
            pose_wrist = (
                pose_landmarks[matched_pose_wrist_index]
                if matched_pose_wrist_index in (15, 16)
                else None
            )

            for index, lm in enumerate(hand_landmarks.landmark):
                aligned_z = lm.z
                if pose_wrist is not None:
                    # Keep finger depth shape from hand model, but anchor it to pose wrist depth.
                    aligned_z = pose_wrist.z + (lm.z - hand_wrist.z)

                features["hands"][target_side][index] = normalize_point(
                    (lm.x, lm.y, aligned_z),
                    root_xyz,
                    cos_theta,
                    sin_theta,
                    shoulder_width,
                    orientation_flip,
                )

    if face_results.multi_face_landmarks:
        first_face = face_results.multi_face_landmarks[0]
        face_nose = first_face.landmark[1]
        for index in sorted(BASIC_FACE_LANDMARKS):
            lm = first_face.landmark[index]
            aligned_z = root_xyz[2] + (lm.z - face_nose.z)
            features["face"][index] = normalize_point(
                (lm.x, lm.y, aligned_z),
                root_xyz,
                cos_theta,
                sin_theta,
                shoulder_width,
                orientation_flip,
            )

    return features


def normalized_to_canvas(point_xy, width, height, pixels_per_unit=180):
    center_x = width // 2
    center_y = int(height * 0.28)
    x = int(center_x + point_xy[0] * pixels_per_unit)
    y = int(center_y + point_xy[1] * pixels_per_unit)
    return x, y


def draw_normalized_skeleton(canvas, normalized_features, pose_connections, hand_connections):
    height, width = canvas.shape[:2]
    canvas[:] = 0

    if normalized_features is None:
        cv2.putText(
            canvas,
            "Normalized skeleton: waiting for nose + shoulders",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 170, 255),
            2,
            cv2.LINE_AA,
        )
        return

    root_px = normalized_to_canvas((0.0, 0.0), width, height)
    cv2.circle(canvas, root_px, 6, (0, 255, 0), cv2.FILLED, cv2.LINE_AA)
    cv2.putText(
        canvas,
        "root(nose)",
        (root_px[0] + 8, root_px[1] - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 0),
        1,
        cv2.LINE_AA,
    )

    pose_points = normalized_features["pose"]
    for start_index, end_index in pose_connections:
        if start_index in pose_points and end_index in pose_points:
            p1 = normalized_to_canvas(pose_points[start_index], width, height)
            p2 = normalized_to_canvas(pose_points[end_index], width, height)
            cv2.line(canvas, p1, p2, (0, 255, 180), 2, cv2.LINE_AA)

    for point_xy in pose_points.values():
        p = normalized_to_canvas(point_xy, width, height)
        cv2.circle(canvas, p, 4, (0, 255, 180), cv2.FILLED, cv2.LINE_AA)

    for hand_side, hand_color in (("left", (255, 180, 0)), ("right", (0, 0, 255))):
        hand_points = normalized_features["hands"][hand_side]
        hand_meta = normalized_features.get("hands_meta", {}).get(hand_side)
        for start_index, end_index in hand_connections:
            if start_index in hand_points and end_index in hand_points:
                p1 = normalized_to_canvas(hand_points[start_index], width, height)
                p2 = normalized_to_canvas(hand_points[end_index], width, height)
                cv2.line(canvas, p1, p2, hand_color, 2, cv2.LINE_AA)

        for point_xy in hand_points.values():
            p = normalized_to_canvas(point_xy, width, height)
            cv2.circle(canvas, p, 3, hand_color, cv2.FILLED, cv2.LINE_AA)

        if 0 in hand_points:
            wrist_px = normalized_to_canvas(hand_points[0], width, height)
            if hand_meta is not None:
                pose_side = hand_meta.get("matched_pose_side")
                pose_side_text = pose_side[0].upper() if pose_side in ("left", "right") else "?"
                label_text = f"raw:{hand_meta['raw_label'][0].upper()} pose:{pose_side_text}"
            else:
                label_text = f"{hand_side.upper()} HAND"
            cv2.putText(
                canvas,
                label_text,
                (wrist_px[0] + 10, wrist_px[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                hand_color,
                2,
                cv2.LINE_AA,
            )

    for point_xy in normalized_features["face"].values():
        p = normalized_to_canvas(point_xy, width, height)
        cv2.circle(canvas, p, 3, (0, 255, 255), cv2.FILLED, cv2.LINE_AA)

    pose_wrist_points = []
    if 15 in pose_points:
        pose_wrist_points.append(normalized_to_canvas(pose_points[15], width, height))
    if 16 in pose_points:
        pose_wrist_points.append(normalized_to_canvas(pose_points[16], width, height))

    hand_wrist_points = []
    for hand_side in ("left", "right"):
        hand_points = normalized_features["hands"][hand_side]
        if 0 in hand_points:
            hand_wrist_points.append(normalized_to_canvas(hand_points[0], width, height))

    used_hand_indices = set()
    for pose_wrist_point in pose_wrist_points:
        best_hand_index = None
        best_distance_sq = None

        for hand_index, hand_wrist_point in enumerate(hand_wrist_points):
            if hand_index in used_hand_indices:
                continue
            dx = pose_wrist_point[0] - hand_wrist_point[0]
            dy = pose_wrist_point[1] - hand_wrist_point[1]
            distance_sq = dx * dx + dy * dy
            if best_distance_sq is None or distance_sq < best_distance_sq:
                best_distance_sq = distance_sq
                best_hand_index = hand_index

        if best_hand_index is not None:
            cv2.line(
                canvas,
                pose_wrist_point,
                hand_wrist_points[best_hand_index],
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            used_hand_indices.add(best_hand_index)

    shoulder_width = normalized_features["meta"]["scale_shoulder_width"]
    shoulder_angle_deg = normalized_features["meta"]["shoulder_angle_deg"]
    cv2.putText(
        canvas,
        f"Normalized view | scale={shoulder_width:.3f} angle={shoulder_angle_deg:.1f} deg",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (220, 220, 220),
        2,
        cv2.LINE_AA,
    )


def main():
    args = parse_args()
    source = resolve_capture_source(args.source)

    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video source: {args.source}")

    mp_hands = mp.solutions.hands
    mp_face_mesh = mp.solutions.face_mesh
    mp_pose = mp.solutions.pose
    mp_drawing = mp.solutions.drawing_utils
    mp_styles = mp.solutions.drawing_styles

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=args.max_hands,
        min_detection_confidence=args.min_detection_confidence,
        min_tracking_confidence=args.min_tracking_confidence,
        model_complexity=1,
    )
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=args.min_detection_confidence,
        min_tracking_confidence=args.min_tracking_confidence,
    )
    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=args.max_faces,
        refine_landmarks=True,
        min_detection_confidence=args.min_detection_confidence,
        min_tracking_confidence=args.min_tracking_confidence,
    )

    main_window_name = "main window"
    skeleton_window_name = "original skeleton"
    normalized_window_name = "normalized skeleton"
    info_window_name = "tracking xyz info"
    cv2.namedWindow(main_window_name)
    cv2.namedWindow(skeleton_window_name)
    cv2.namedWindow(normalized_window_name)
    cv2.namedWindow(info_window_name)
    windows_positioned = False

    print("Press q or ESC to quit.")

    try:
        while True:
            success, frame = capture.read()
            if not success:
                break

            if not args.no_mirror:
                frame = cv2.flip(frame, 1)

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb_frame.flags.writeable = False
            results = hands.process(rgb_frame)
            pose_results = pose.process(rgb_frame)
            face_results = face_mesh.process(rgb_frame)
            rgb_frame.flags.writeable = True

            normalized_features = build_normalized_features(
                pose_results,
                results,
                face_results,
            )
            tracking_info = collect_tracking_xyz(pose_results, results)

            skeleton_frame = frame.copy()
            skeleton_frame[:] = 0
            normalized_frame = frame.copy()
            normalized_frame[:] = 0
            info_frame = frame.copy()
            info_frame[:] = 0

            if pose_results.pose_landmarks:
                draw_upper_body_pose(
                    frame,
                    pose_results.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS,
                    (0, 255, 180),
                    3,
                )
                draw_upper_body_pose(
                    skeleton_frame,
                    pose_results.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS,
                    (0, 255, 180),
                    3,
                )

            if results.multi_hand_landmarks and results.multi_handedness:
                for hand_landmarks, handedness in zip(
                    results.multi_hand_landmarks, results.multi_handedness
                ):
                    label = handedness.classification[0].label
                    hand_color, color_name = get_hand_color(label)

                    mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                        mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=2, circle_radius=2),
                        mp_drawing.DrawingSpec(color=hand_color, thickness=2),
                    )
                    mp_drawing.draw_landmarks(
                        skeleton_frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                        mp_drawing.DrawingSpec(color=hand_color, thickness=2, circle_radius=2),
                        mp_drawing.DrawingSpec(color=hand_color, thickness=2),
                    )

                    draw_landmark_indices(
                        frame,
                        hand_landmarks,
                        f"{label} Hand ({color_name})",
                        hand_color,
                    )

            if face_results.multi_face_landmarks:
                for face_landmarks in face_results.multi_face_landmarks:
                    mp_drawing.draw_landmarks(
                        image=frame,
                        landmark_list=face_landmarks,
                        connections=mp_face_mesh.FACEMESH_CONTOURS,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=mp_styles.get_default_face_mesh_contours_style(),
                    )
                    mp_drawing.draw_landmarks(
                        image=skeleton_frame,
                        landmark_list=face_landmarks,
                        connections=mp_face_mesh.FACEMESH_CONTOURS,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=mp_drawing.DrawingSpec(
                            color=(180, 180, 180), thickness=1
                        ),
                    )
                    draw_face_indices(frame, face_landmarks, (0, 255, 255), show_indices=True)
                    draw_face_indices(
                        skeleton_frame,
                        face_landmarks,
                        (0, 255, 255),
                        show_indices=False,
                    )

            if pose_results.pose_landmarks and results.multi_hand_landmarks:
                connect_pose_hands_2d(frame, pose_results.pose_landmarks, results)
                connect_pose_hands_2d(skeleton_frame, pose_results.pose_landmarks, results)

            if normalized_features is not None:
                shoulder_width = normalized_features["meta"]["scale_shoulder_width"]
                shoulder_angle_deg = normalized_features["meta"]["shoulder_angle_deg"]
                cv2.putText(
                    frame,
                    "Normalized (nose-root + shoulder-rotation + shoulder-scale="
                    f"{shoulder_width:.3f}, angle={shoulder_angle_deg:.1f} deg)",
                    (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )
                draw_depth_debug(frame, normalized_features)
            else:
                cv2.putText(
                    frame,
                    "Normalization waiting for nose + both shoulders",
                    (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 170, 255),
                    2,
                    cv2.LINE_AA,
                )

            draw_normalized_skeleton(
                normalized_frame,
                normalized_features,
                mp_pose.POSE_CONNECTIONS,
                mp_hands.HAND_CONNECTIONS,
            )
            draw_tracking_info_panel(info_frame, tracking_info)

            cv2.imshow(main_window_name, frame)
            cv2.imshow(skeleton_window_name, skeleton_frame)
            cv2.imshow(normalized_window_name, normalized_frame)
            cv2.imshow(info_window_name, info_frame)

            if not windows_positioned:
                frame_height, frame_width = frame.shape[:2]
                main_x = 40
                main_y = 40
                gap = 20
                cv2.moveWindow(main_window_name, main_x, main_y)
                cv2.moveWindow(skeleton_window_name, main_x + frame_width + gap, main_y)
                cv2.moveWindow(normalized_window_name, main_x + 2 * (frame_width + gap), main_y)
                cv2.moveWindow(
                    info_window_name,
                    main_x,
                    main_y + frame_height + gap,
                )
                windows_positioned = True

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        face_mesh.close()
        pose.close()
        hands.close()
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()