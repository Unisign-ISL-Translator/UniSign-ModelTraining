"""
Dataset loader for isolated sign language recognition.
Loads normalized skeleton JSONs from Skeleton-JSON/normalized/<gloss>/<video>_N.json
"""
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


# Joint ordering matches extraction script output:
# leftHand(21) + rightHand(21) + face(13) + pose(14) = 69 joints
NUM_HAND = 21
NUM_FACE = 13
NUM_BODY = 14
NUM_JOINTS = NUM_HAND * 2 + NUM_FACE + NUM_BODY  # 69


def load_skeleton_json(json_path):
    """Load a normalized skeleton JSON and return (T, V, 2) array."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    frames = data["frames"]
    T = len(frames)
    if T == 0:
        return np.zeros((1, NUM_JOINTS, 2), dtype=np.float32)

    skeleton = np.zeros((T, NUM_JOINTS, 2), dtype=np.float32)

    for t, frame in enumerate(frames):
        joint_idx = 0

        # Left hand (21 joints)
        for pt in frame.get("leftHand", []):
            if joint_idx < NUM_HAND:
                skeleton[t, joint_idx, 0] = pt["x"]
                skeleton[t, joint_idx, 1] = pt["y"]
            joint_idx += 1
        joint_idx = NUM_HAND  # ensure offset

        # Right hand (21 joints)
        for pt in frame.get("rightHand", []):
            if joint_idx < NUM_HAND * 2:
                skeleton[t, joint_idx, 0] = pt["x"]
                skeleton[t, joint_idx, 1] = pt["y"]
            joint_idx += 1
        joint_idx = NUM_HAND * 2

        # Face (13 joints)
        for pt in frame.get("face", []):
            if joint_idx < NUM_HAND * 2 + NUM_FACE:
                skeleton[t, joint_idx, 0] = pt["x"]
                skeleton[t, joint_idx, 1] = pt["y"]
            joint_idx += 1
        joint_idx = NUM_HAND * 2 + NUM_FACE

        # Body/Pose (14 joints)
        for pt in frame.get("pose", []):
            if joint_idx < NUM_JOINTS:
                skeleton[t, joint_idx, 0] = pt["x"]
                skeleton[t, joint_idx, 1] = pt["y"]
            joint_idx += 1

    return skeleton


class SignLanguageDataset(Dataset):
    """
    Dataset for isolated sign language recognition.

    Each sample is a skeleton sequence loaded from a normalized JSON file.
    Labels are derived from the parent folder name (gloss).
    """

    def __init__(self, samples, gloss_to_idx, max_len=150, augment=False):
        """
        Args:
            samples: list of (json_path, gloss_name)
            gloss_to_idx: dict mapping gloss name → class index
            max_len: maximum sequence length (pad/truncate)
            augment: whether to apply data augmentation
        """
        self.samples = samples
        self.gloss_to_idx = gloss_to_idx
        self.max_len = max_len
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        json_path, gloss = self.samples[idx]
        label = self.gloss_to_idx[gloss]

        skeleton = load_skeleton_json(json_path)  # (T, V, C)

        if self.augment:
            skeleton = self._augment(skeleton)

        # Pad or truncate to max_len
        T = skeleton.shape[0]
        if T > self.max_len:
            # Random crop during training, center crop during eval
            if self.augment:
                start = random.randint(0, T - self.max_len)
            else:
                start = (T - self.max_len) // 2
            skeleton = skeleton[start : start + self.max_len]
            seq_len = self.max_len
        else:
            pad = np.zeros((self.max_len - T, NUM_JOINTS, 2), dtype=np.float32)
            skeleton = np.concatenate([skeleton, pad], axis=0)
            seq_len = T

        skeleton = torch.tensor(skeleton, dtype=torch.float32)
        return skeleton, label, seq_len

    def _augment(self, skeleton):
        """Apply data augmentation to skeleton sequence."""
        # Temporal dropout: randomly drop 15% of frames
        T = skeleton.shape[0]
        if T > 10:
            keep_ratio = random.uniform(0.80, 1.0)
            keep_n = max(5, int(T * keep_ratio))
            indices = sorted(random.sample(range(T), keep_n))
            skeleton = skeleton[indices]

        # Spatial jitter: add small Gaussian noise
        noise = np.random.normal(0, 0.01, skeleton.shape).astype(np.float32)
        skeleton = skeleton + noise

        # Random scaling
        scale = random.uniform(0.9, 1.1)
        skeleton = skeleton * scale

        return skeleton


def build_gloss_dict(data_dir):
    """Build gloss-to-index mapping from directory structure."""
    data_path = Path(data_dir)
    glosses = sorted([d.name for d in data_path.iterdir() if d.is_dir()])
    gloss_to_idx = {g: i for i, g in enumerate(glosses)}
    idx_to_gloss = {i: g for g, i in gloss_to_idx.items()}
    return gloss_to_idx, idx_to_gloss


def collect_samples(data_dir):
    """Collect all (json_path, gloss) pairs from normalized skeleton directory."""
    data_path = Path(data_dir)
    samples = []
    for gloss_dir in sorted(data_path.iterdir()):
        if not gloss_dir.is_dir():
            continue
        gloss = gloss_dir.name
        for json_file in sorted(gloss_dir.glob("*_N.json")):
            samples.append((str(json_file), gloss))
    return samples


def train_val_split(samples, val_ratio=0.2, seed=42):
    """Split samples into train and validation sets.
    
    Strategy:
    - Hold out t07 takes from each signer (unseen takes from known signers)
    - Hold out test signer files (unseen signer entirely)
    - Everything else goes to training
    
    This gives validation with both seen-signer-unseen-take and unseen-signer samples.
    Falls back to stratified random split if no matching files are found.
    """
    rng = random.Random(seed)

    train_samples = []
    val_samples = []

    for path, gloss in samples:
        filename = Path(path).stem.lower()
        # Validation: original t07 takes (not synthetic copies)
        if "_t07_" in filename and "syn" not in filename:
            val_samples.append((path, gloss))
        # Validation: test signer files (not synthetic copies)
        elif "test" in filename and "syn" not in filename:
            val_samples.append((path, gloss))
        else:
            train_samples.append((path, gloss))

    # Fallback: if no t07 files found, use random stratified split
    if len(val_samples) == 0:
        print("WARNING: No '_t07_' files found, falling back to random stratified split")
        by_gloss = {}
        for path, gloss in samples:
            by_gloss.setdefault(gloss, []).append((path, gloss))

        for gloss, items in by_gloss.items():
            rng.shuffle(items)
            n_val = max(1, int(len(items) * val_ratio))
            val_samples.extend(items[:n_val])
            train_samples.extend(items[n_val:])

    return train_samples, val_samples


def collate_fn(batch):
    """Custom collate: stack skeletons and return lengths."""
    skeletons, labels, lengths = zip(*batch)
    skeletons = torch.stack(skeletons, dim=0)
    labels = torch.tensor(labels, dtype=torch.long)
    lengths = torch.tensor(lengths, dtype=torch.long)
    return skeletons, labels, lengths
