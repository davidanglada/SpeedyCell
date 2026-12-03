"""Local responsibility with representable targets and unit object mass."""

import numpy as np


def _dense_assignment(
    points, old_labels, grid=64, offset_limit=1.5, ensure_coverage=False, size=256
):
    points = np.asarray(points, np.float32).reshape(-1, 2)
    if not np.isfinite(points).all() or (points < 0).any() or (points > size - 1).any():
        raise ValueError("Invalid original-image target")
    anchors = np.stack(np.meshgrid(np.arange(grid), np.arange(grid)), -1).reshape(-1, 2)
    labels = np.where(np.asarray(old_labels) < 0, -1, 0).astype(np.float32)
    offsets = np.zeros((grid * grid, 2), np.float32)
    assignment = np.full(grid * grid, -1, np.int64)
    conflicts = ties = 0
    if len(points):
        cells = np.floor((points + 0.5) / (size / grid)).astype(int)
        compatible = np.abs(anchors[:, None] - cells[None]).max(-1) <= 1
        delta = (points[None] + 0.5) / (size / grid) - (anchors[:, None] + 0.5)
        compatible &= np.abs(delta).max(-1) < offset_limit
        cost = np.where(compatible, np.square(delta).sum(-1), np.inf)
        chosen = cost.argmin(1)
        available = compatible.any(1)
        tied = available & ((cost == cost.min(1, keepdims=True)).sum(1) > 1)
        labels[tied] = -1
        positive = available & ~tied
        assignment[positive] = chosen[positive]
        offsets[positive] = delta[np.flatnonzero(positive), chosen[positive]]
        labels[positive] = 1
        conflicts, ties = int((compatible.sum(1) > 1).sum()), int(tied.sum())
    counts = np.bincount(assignment[assignment >= 0], minlength=len(points))
    repaired = 0
    if ensure_coverage and (counts == 0).any():
        # Reserve one distinct compatible anchor per GT when coverage requires it.
        # Keep all other assignments, including ignored exact ties.
        from scipy.optimize import linear_sum_assignment

        feasible = compatible & (np.abs(delta).max(-1) < offset_limit)
        gt, reserved = linear_sum_assignment(np.where(feasible, cost, np.inf).T)
        if len(gt) != len(points):
            raise ValueError("No complete representable 3x3 assignment exists")
        repaired = int(np.sum(assignment[reserved] != gt))
        assignment[reserved] = gt
        labels[reserved] = 1
        offsets[reserved] = delta[reserved, gt]
        counts = np.bincount(assignment[assignment >= 0], minlength=len(points))
    if (counts == 0).any():
        raise ValueError("Local assignment loses a GT; diagnose before training")
    if np.any(np.abs(offsets[labels == 1]) >= offset_limit):
        raise ValueError("Target outside representable open offset range; never clip")
    weights = (labels >= 0).astype(np.float32)
    weights[labels == 1] = 1 / counts[assignment[labels == 1]]
    return dict(
        labels=labels,
        offsets=offsets,
        gt_index=assignment,
        weights=weights,
        responsibility_counts=counts,
        compatible_conflicts=conflicts,
        ignored_ties=ties,
        coverage_reassignments=repaired,
    )


# Sparse enumeration of the same <=9 local candidates per GT; exact reference fallback.


def assign_local(
    points, old_labels, grid=64, offset_limit=1.5, ensure_coverage=False, size=256
):
    points = np.asarray(points, np.float32).reshape(-1, 2)
    if not np.isfinite(points).all() or (points < 0).any() or (points > size - 1).any():
        raise ValueError("Invalid target")
    if not len(points):
        return _dense_assignment(
            points, old_labels, grid, offset_limit, ensure_coverage, size
        )
    coords = (points + 0.5) / (size / grid)
    cells = np.floor(coords).astype(int)
    shifts = np.array([(x, y) for y in [-1, 0, 1] for x in [-1, 0, 1]])
    anchors = (cells[:, None, :] + shifts).reshape(-1, 2)
    gt = np.repeat(np.arange(len(points)), 9)
    delta = coords[gt] - (anchors + 0.5)
    valid = (
        (anchors >= 0).all(1)
        & (anchors < grid).all(1)
        & (np.abs(delta).max(1) < offset_limit)
    )
    anchors, gt, delta = anchors[valid], gt[valid], delta[valid]
    idx = anchors[:, 1] * grid + anchors[:, 0]
    cost = np.square(delta).sum(1)
    order = np.lexsort((gt, cost, idx))
    idx, gt, delta, cost = idx[order], gt[order], delta[order], cost[order]
    first = np.r_[True, idx[1:] != idx[:-1]]
    starts = np.flatnonzero(first)
    end = np.r_[starts[1:], len(idx)]
    tied = np.array([b - a > 1 and cost[a] == cost[a + 1] for a, b in zip(starts, end)])
    labels = np.where(np.asarray(old_labels) < 0, -1, 0).astype(np.float32)
    off = np.zeros((grid * grid, 2), np.float32)
    assignment = np.full(grid * grid, -1, np.int64)
    labels[idx[starts[tied]]] = -1
    sel = starts[~tied]
    labels[idx[sel]] = 1
    off[idx[sel]] = delta[sel]
    assignment[idx[sel]] = gt[sel]
    counts = np.bincount(assignment[assignment >= 0], minlength=len(points))
    if (counts == 0).any():
        return _dense_assignment(
            points, old_labels, grid, offset_limit, ensure_coverage, size
        )
    weights = (labels >= 0).astype(np.float32)
    weights[labels == 1] = 1 / counts[assignment[labels == 1]]
    return dict(
        labels=labels,
        offsets=off,
        gt_index=assignment,
        weights=weights,
        responsibility_counts=counts,
        compatible_conflicts=int(np.sum(end - starts > 1)),
        ignored_ties=int(tied.sum()),
        coverage_reassignments=0,
    )
