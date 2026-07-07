"""Small geometry helpers for camera conversion and model alignment."""

from __future__ import annotations

import numpy as np


def rotation_matrix_to_quaternion_wxyz(rotation: np.ndarray) -> tuple[float, float, float, float]:
    """Convert a 3x3 rotation matrix to COLMAP's qw qx qy qz order."""

    r = np.asarray(rotation, dtype=float)
    trace = float(np.trace(r))
    if trace > 0:
        s = (trace + 1.0) ** 0.5 * 2.0
        qw = 0.25 * s
        qx = (r[2, 1] - r[1, 2]) / s
        qy = (r[0, 2] - r[2, 0]) / s
        qz = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = (1.0 + r[0, 0] - r[1, 1] - r[2, 2]) ** 0.5 * 2.0
        qw = (r[2, 1] - r[1, 2]) / s
        qx = 0.25 * s
        qy = (r[0, 1] + r[1, 0]) / s
        qz = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = (1.0 + r[1, 1] - r[0, 0] - r[2, 2]) ** 0.5 * 2.0
        qw = (r[0, 2] - r[2, 0]) / s
        qx = (r[0, 1] + r[1, 0]) / s
        qy = 0.25 * s
        qz = (r[1, 2] + r[2, 1]) / s
    else:
        s = (1.0 + r[2, 2] - r[0, 0] - r[1, 1]) ** 0.5 * 2.0
        qw = (r[1, 0] - r[0, 1]) / s
        qx = (r[0, 2] + r[2, 0]) / s
        qy = (r[1, 2] + r[2, 1]) / s
        qz = 0.25 * s
    norm = float(np.linalg.norm([qw, qx, qy, qz]))
    return (qw / norm, qx / norm, qy / norm, qz / norm)


def camera_to_world_to_colmap(camera_to_world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert camera-to-world pose to COLMAP world-to-camera R and t."""

    c2w = np.asarray(camera_to_world, dtype=float)
    rotation_cw = c2w[:3, :3]
    center_world = c2w[:3, 3]
    rotation_wc = rotation_cw.T
    translation = -rotation_wc @ center_world
    return rotation_wc, translation


def project_point(point_world: np.ndarray, rotation_wc: np.ndarray, translation: np.ndarray, intrinsics: np.ndarray) -> tuple[float, float]:
    """Project a 3D point using COLMAP world-to-camera extrinsics."""

    point_cam = rotation_wc @ np.asarray(point_world, dtype=float) + np.asarray(translation, dtype=float)
    if point_cam[2] == 0:
        raise ValueError("Cannot project a point with zero camera depth.")
    pixel = np.asarray(intrinsics, dtype=float) @ (point_cam / point_cam[2])
    return float(pixel[0]), float(pixel[1])


def umeyama_similarity(source: np.ndarray, target: np.ndarray, with_scale: bool = True) -> dict[str, np.ndarray | float]:
    """Estimate similarity transform target ~= scale * R * source + t."""

    src = np.asarray(source, dtype=float)
    dst = np.asarray(target, dtype=float)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3 or src.shape[0] < 3:
        raise ValueError("Umeyama alignment requires matching Nx3 arrays with at least 3 points.")
    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    src_centered = src - mu_src
    dst_centered = dst - mu_dst
    covariance = dst_centered.T @ src_centered / src.shape[0]
    u, singular, vt = np.linalg.svd(covariance)
    d = np.ones(3)
    if np.linalg.det(u @ vt) < 0:
        d[-1] = -1
    rotation = u @ np.diag(d) @ vt
    scale = 1.0
    if with_scale:
        variance = float((src_centered**2).sum() / src.shape[0])
        scale = float((singular * d).sum() / variance)
    translation = mu_dst - scale * rotation @ mu_src
    aligned = scale * (rotation @ src.T).T + translation
    residual = float(np.sqrt(np.mean(np.sum((aligned - dst) ** 2, axis=1))))
    return {"scale": scale, "rotation": rotation, "translation": translation, "residual": residual}


def known_distance_scale(point_a: np.ndarray, point_b: np.ndarray, known_distance: float) -> float:
    """Compute a scale factor from two model points and a real distance."""

    if known_distance <= 0:
        raise ValueError("known_distance must be positive.")
    measured = float(np.linalg.norm(np.asarray(point_a, dtype=float) - np.asarray(point_b, dtype=float)))
    if measured <= 0:
        raise ValueError("Model point distance must be positive.")
    return float(known_distance / measured)
