import numpy as np


def normalize_single_hand(coords: np.ndarray) -> np.ndarray:
    """
    تطبيع إحداثيات يد واحدة (63 قيمة لـ x,y,z أو 42 قيمة لـ x,y)
    نسبةً إلى المعصم (نقطة 0) وحجم اليد.
    """
    arr = np.asarray(coords, dtype=np.float32).flatten()

    if arr.size == 63:
        dims = 3
    elif arr.size == 42:
        dims = 2
    else:
        raise ValueError(f"Unsupported coordinate size: {arr.size} (expected 63 or 42)")

    if np.allclose(arr, 0.0):
        return np.zeros_like(arr)

    points = arr.reshape(21, dims)
    wrist = points[0].copy()
    relative_points = points - wrist

    distances = np.linalg.norm(relative_points, axis=1)
    max_distance = np.max(distances)

    if max_distance > 1e-6:
        normalized_points = relative_points / max_distance
    else:
        normalized_points = relative_points

    return np.round(normalized_points.flatten(), 6)


def normalize_two_hands(
    left_coords: np.ndarray,
    right_coords: np.ndarray,
    has_left: int,
    has_right: int
) -> np.ndarray:
    """
    دمج وتطبيع اليدين معاً في متجه واحد بطول 128 قيمة:
    [has_left, has_right] + 63 (Left) + 63 (Right)
    """
    left_norm = normalize_single_hand(left_coords)
    right_norm = normalize_single_hand(right_coords)
    flags = np.array([float(has_left), float(has_right)], dtype=np.float32)
    return np.concatenate([flags, left_norm, right_norm])