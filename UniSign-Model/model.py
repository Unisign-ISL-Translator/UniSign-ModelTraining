"""
Spatial-Temporal Graph Convolutional Network layers for skeleton-based
sign language recognition.

Joint layout (69 joints total):
  - Left hand:  indices 0-20   (21 joints)
  - Right hand: indices 21-41  (21 joints)
  - Face:       indices 42-54  (13 joints)
  - Body/Pose:  indices 55-68  (14 joints)
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Joint connectivity definitions ──────────────────────────────────────────

def _hand_edges():
    """21-joint MediaPipe hand: wrist(0) → 5 fingers."""
    edges = []
    # Thumb: 0-1-2-3-4
    for a, b in [(0, 1), (1, 2), (2, 3), (3, 4)]:
        edges.append((a, b))
    # Index: 0-5-6-7-8
    for a, b in [(0, 5), (5, 6), (6, 7), (7, 8)]:
        edges.append((a, b))
    # Middle: 0-9-10-11-12
    for a, b in [(0, 9), (9, 10), (10, 11), (11, 12)]:
        edges.append((a, b))
    # Ring: 0-13-14-15-16
    for a, b in [(0, 13), (13, 14), (14, 15), (15, 16)]:
        edges.append((a, b))
    # Pinky: 0-17-18-19-20
    for a, b in [(0, 17), (17, 18), (18, 19), (19, 20)]:
        edges.append((a, b))
    return edges


def _face_edges():
    """13 MediaPipe face landmarks - connect them in a simple chain/star."""
    # Indices in extraction: [0,1,4,10,33,61,133,152,263,291,362,13,14]
    # We treat them as local indices 0..12 and connect nose-root to all.
    edges = []
    center = 0  # nose tip
    for i in range(1, 13):
        edges.append((center, i))
    # Also connect mouth corners
    edges.append((11, 12))  # upper/lower lip
    return edges


def _body_edges():
    """14 MediaPipe pose points (indices 11-24 remapped to 0-13).
    11=L_shoulder, 12=R_shoulder, 13=L_elbow, 14=R_elbow,
    15=L_wrist, 16=R_wrist, 17=L_pinky, 18=R_pinky,
    19=L_index, 20=R_index, 21=L_thumb, 22=R_thumb,
    23=L_hip, 24=R_hip
    """
    # Remapped: 0=L_shoulder,1=R_shoulder,2=L_elbow,3=R_elbow,
    # 4=L_wrist,5=R_wrist,6=L_pinky,7=R_pinky,
    # 8=L_index,9=R_index,10=L_thumb,11=R_thumb,12=L_hip,13=R_hip
    edges = [
        (0, 1),    # L_shoulder - R_shoulder
        (0, 2),    # L_shoulder - L_elbow
        (1, 3),    # R_shoulder - R_elbow
        (2, 4),    # L_elbow - L_wrist
        (3, 5),    # R_elbow - R_wrist
        (4, 6),    # L_wrist - L_pinky
        (4, 8),    # L_wrist - L_index
        (4, 10),   # L_wrist - L_thumb
        (5, 7),    # R_wrist - R_pinky
        (5, 9),    # R_wrist - R_index
        (5, 11),   # R_wrist - R_thumb
        (0, 12),   # L_shoulder - L_hip
        (1, 13),   # R_shoulder - R_hip
        (12, 13),  # L_hip - R_hip
    ]
    return edges


# Number of joints per part
NUM_HAND_JOINTS = 21
NUM_FACE_JOINTS = 13
NUM_BODY_JOINTS = 14
NUM_TOTAL_JOINTS = NUM_HAND_JOINTS * 2 + NUM_FACE_JOINTS + NUM_BODY_JOINTS  # 69


def build_full_adjacency():
    """Build adjacency for the full 69-joint skeleton."""
    N = NUM_TOTAL_JOINTS
    A = np.zeros((N, N), dtype=np.float32)

    # Left hand: joints 0-20
    for a, b in _hand_edges():
        A[a, b] = 1
        A[b, a] = 1

    # Right hand: joints 21-41
    offset_r = NUM_HAND_JOINTS
    for a, b in _hand_edges():
        A[a + offset_r, b + offset_r] = 1
        A[b + offset_r, a + offset_r] = 1

    # Face: joints 42-54
    offset_f = NUM_HAND_JOINTS * 2
    for a, b in _face_edges():
        A[a + offset_f, b + offset_f] = 1
        A[b + offset_f, a + offset_f] = 1

    # Body: joints 55-68
    offset_b = NUM_HAND_JOINTS * 2 + NUM_FACE_JOINTS
    for a, b in _body_edges():
        A[a + offset_b, b + offset_b] = 1
        A[b + offset_b, a + offset_b] = 1

    # Cross-part connections: wrists to hands, shoulders to body
    # Left wrist (body idx 4 → global 55+4=59) ↔ left hand root (0)
    A[0, 59] = 1; A[59, 0] = 1
    # Right wrist (body idx 5 → global 55+5=60) ↔ right hand root (21)
    A[21, 60] = 1; A[60, 21] = 1

    # Hand ↔ Face connections (for distinguishing signs at different face positions)
    # Face landmarks: 42=nose, 43=nose_bridge, 44=?, 45=forehead(MP10),
    #   46=L_eye_inner, 47=L_mouth, 48=L_eye_outer, 49=chin(MP152),
    #   50=R_eye_inner, 51=R_mouth, 52=R_eye_outer, 53=upper_lip, 54=lower_lip
    NOSE = 42
    FOREHEAD = 45
    CHIN = 49
    UPPER_LIP = 53
    L_HAND_ROOT = 0
    R_HAND_ROOT = 21

    # Left hand root ↔ key face landmarks
    for face_jt in [NOSE, FOREHEAD, CHIN, UPPER_LIP]:
        A[L_HAND_ROOT, face_jt] = 1; A[face_jt, L_HAND_ROOT] = 1
        A[R_HAND_ROOT, face_jt] = 1; A[face_jt, R_HAND_ROOT] = 1

    # Face ↔ Body (nose to shoulders for head position context)
    L_SHOULDER = 55  # body idx 0 → global 55
    R_SHOULDER = 56  # body idx 1 → global 56
    A[NOSE, L_SHOULDER] = 1; A[L_SHOULDER, NOSE] = 1
    A[NOSE, R_SHOULDER] = 1; A[R_SHOULDER, NOSE] = 1

    # Self-loops
    np.fill_diagonal(A, 1)

    return A


def normalize_adjacency(A):
    """Symmetric normalization: D^{-1/2} A D^{-1/2}."""
    D = np.sum(A, axis=1)
    D_inv_sqrt = np.where(D > 0, np.power(D, -0.5), 0)
    D_mat = np.diag(D_inv_sqrt)
    return D_mat @ A @ D_mat


# ── STGCN Layers ────────────────────────────────────────────────────────────

class SpatialGraphConv(nn.Module):
    """Graph convolution on the spatial (joint) dimension."""

    def __init__(self, in_channels, out_channels, A, adaptive=True):
        super().__init__()
        self.num_joints = A.shape[0]
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.bn = nn.BatchNorm2d(out_channels)

        # Fixed adjacency
        self.register_buffer("A", torch.tensor(A, dtype=torch.float32))

        # Learnable adjacency residual
        self.adaptive = adaptive
        if adaptive:
            self.PA = nn.Parameter(torch.zeros_like(self.A))

    def forward(self, x):
        # x: (B, C, T, V)
        A = self.A + self.PA if self.adaptive else self.A
        # Spatial aggregation
        x = torch.einsum("bctu,uv->bctv", x, A)
        x = self.conv(x)
        x = self.bn(x)
        return x


class TemporalConv(nn.Module):
    """1D temporal convolution across frames."""

    def __init__(self, channels, kernel_size=9):
        super().__init__()
        pad = (kernel_size - 1) // 2
        self.conv = nn.Conv2d(channels, channels, kernel_size=(kernel_size, 1), padding=(pad, 0))
        self.bn = nn.BatchNorm2d(channels)

    def forward(self, x):
        return self.bn(self.conv(x))


class STGCNBlock(nn.Module):
    """One spatial-temporal GCN block with residual connection."""

    def __init__(self, in_channels, out_channels, A, temporal_kernel=9, stride=1, adaptive=True):
        super().__init__()
        self.sgcn = SpatialGraphConv(in_channels, out_channels, A, adaptive=adaptive)
        self.tconv = TemporalConv(out_channels, kernel_size=temporal_kernel)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(0.1)

        # Residual projection
        if in_channels != out_channels:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.residual = nn.Identity()

        # Temporal stride
        self.stride = stride
        if stride > 1:
            self.pool = nn.AvgPool2d(kernel_size=(stride, 1))
        else:
            self.pool = None

    def forward(self, x):
        res = self.residual(x)
        x = self.relu(self.sgcn(x))
        x = self.tconv(x)
        x = self.dropout(x)
        if self.pool is not None:
            x = self.pool(x)
            res = self.pool(res)
        return self.relu(x + res)


# ── Full Model ──────────────────────────────────────────────────────────────

class SignLanguageSTGCN(nn.Module):
    """
    STGCN-based isolated sign language recognition model.

    Input:  (B, T, V, C) — batch of skeleton sequences
    Output: (B, num_classes) — classification logits
    """

    def __init__(self, num_classes, in_channels=2, num_joints=69, adaptive=True):
        super().__init__()
        self.num_classes = num_classes
        self.in_channels = in_channels

        # Build normalized adjacency
        A_raw = build_full_adjacency()
        A_norm = normalize_adjacency(A_raw)

        # Input embedding
        self.input_bn = nn.BatchNorm1d(in_channels * num_joints)

        # STGCN layers: progressively increase channels
        self.layers = nn.ModuleList([
            STGCNBlock(in_channels, 64, A_norm, temporal_kernel=9, adaptive=adaptive),
            STGCNBlock(64, 64, A_norm, temporal_kernel=9, adaptive=adaptive),
            STGCNBlock(64, 128, A_norm, temporal_kernel=9, stride=2, adaptive=adaptive),
            STGCNBlock(128, 128, A_norm, temporal_kernel=9, adaptive=adaptive),
            STGCNBlock(128, 256, A_norm, temporal_kernel=9, stride=2, adaptive=adaptive),
            STGCNBlock(256, 256, A_norm, temporal_kernel=9, adaptive=adaptive),
        ])

        # Classification head
        self.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        """
        Args:
            x: (B, T, V, C) skeleton sequence
        Returns:
            logits: (B, num_classes)
        """
        B, T, V, C = x.shape

        # Input normalization: (B, C*V, T)
        x_flat = x.permute(0, 3, 2, 1).reshape(B, C * V, T)
        x_flat = self.input_bn(x_flat)
        # Reshape back to (B, C, T, V)
        x = x_flat.reshape(B, C, V, T).permute(0, 1, 3, 2)  # (B, C, T, V)

        # STGCN blocks
        for layer in self.layers:
            x = layer(x)

        # Global average pooling over time and joints
        x = x.mean(dim=-1).mean(dim=-1)  # (B, 256)

        return self.fc(x)


def build_model(num_classes, in_channels=2, device="cuda"):
    model = SignLanguageSTGCN(
        num_classes=num_classes,
        in_channels=in_channels,
    )
    return model.to(device)
