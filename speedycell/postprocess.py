import numpy as np


def nms(points, scores, threshold, radius):
    if radius <= 0:
        raise ValueError("NMS radius must be positive")
    order = np.flatnonzero(scores >= threshold)
    order = order[np.argsort(-scores[order], kind="stable")]
    keep = []
    bins = {}
    for i in order:
        x, y = points[i]
        key = (int(x // radius), int(y // radius))
        reject = False
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for j in bins.get((key[0] + dx, key[1] + dy), []):
                    a, b = points[j] - points[i]
                    if np.sqrt(a * a + b * b) < radius:
                        reject = True
                        break
            if reject:
                break
        if not reject:
            keep.append(i)
            bins.setdefault(key, []).append(i)
    return np.array(keep, dtype=int)


def anchors(h, w):
    yy, xx = np.meshgrid(np.arange(h // 4), np.arange(w // 4), indexing="ij")
    return np.stack([xx, yy], -1).reshape(-1, 2) + 0.5
