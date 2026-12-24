"""Optional local visual landmarks for a time-decayed DualMemory."""
from dataclasses import dataclass
from numbers import Real

import numpy as np

from . import _integer


@dataclass(frozen=True, slots=True)
class LocalPolicy:
    """Minimum geometric support and separation in time-weighted inlier counts."""
    max_points: int = 160
    min_inliers: int = 8
    min_margin: int = 3
    on_demand: bool = False
    multiview: bool = False
    retry_frames: int = 0
    min_global_confidence: float = .25
    views_per_label: int = 0
    match_overlap: bool = False

    def __post_init__(self):
        n = _integer("max_points", self.max_points, 4)
        if n > 2048 or _integer("min_inliers", self.min_inliers, 4) > n:
            raise ValueError("expected 4 <= min_inliers <= max_points <= 2048")
        if _integer("min_margin", self.min_margin) > n:
            raise ValueError("min_margin exceeds max_points")
        if type(self.on_demand) is not bool or type(self.multiview) is not bool:
            raise TypeError("on_demand and multiview must be booleans")
        _integer("retry_frames", self.retry_frames, 0)
        slots = _integer("views_per_label", self.views_per_label, 0)
        if slots > 64:
            raise ValueError("at most 64 taught views per label")
        object.__setattr__(self, "views_per_label", slots)
        if type(self.match_overlap) is not bool:
            raise TypeError("match_overlap must be a boolean")
        threshold = self.min_global_confidence
        if (isinstance(threshold, bool) or not isinstance(threshold, Real)
                or not 0 <= threshold <= 1):
            raise ValueError("min_global_confidence must be in [0, 1]")
        object.__setattr__(self, "min_global_confidence", float(threshold))
        for key in ("max_points", "min_inliers", "min_margin", "retry_frames"):
            object.__setattr__(self, key, int(getattr(self, key)))


def _cv():
    try:
        import cv2
    except ImportError as exc:
        raise ImportError("Install mushroomnet[video] for local visual memory") from exc
    return cv2


@dataclass(frozen=True, slots=True)
class _Landmarks:
    xy: np.ndarray
    descriptors: np.ndarray

    def pack(self):
        return self.xy.astype("<f4", copy=False).tobytes() + self.descriptors.tobytes()

    @classmethod
    def unpack(cls, data, policy):
        n, rem = divmod(len(data), 40)
        if rem or n > policy.max_points * (2 if policy.multiview else 1):
            raise ValueError("invalid number of local landmarks")
        xy = np.frombuffer(data, "<f4", count=n*2).reshape(n,2)
        if not np.isfinite(xy).all() or (xy < 0).any() or (xy >= (384,216)).any():
            raise ValueError("invalid landmark positions")
        return cls(xy, np.frombuffer(data, np.uint8, offset=n*8).reshape(n,32))


class _Encoder:
    def __init__(self, policy):
        self.cv = _cv()
        self.orb = self.cv.ORB_create(nfeatures=policy.max_points, nlevels=4,
                                       edgeThreshold=15, fastThreshold=15)
        self.limit = policy.max_points

    def _gray(self, image):
        cv = self.cv
        if (image.ndim not in (2,3) or (image.ndim == 3 and image.shape[2] not in (1,3))
                or not image.size or image.dtype not in (np.uint8, np.float32, np.float64)):
            raise ValueError("local memory expects a grayscale or BGR HWC image")
        if image.dtype != np.uint8:
            if not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
                raise ValueError("floating-point local input must be in [0, 1]")
            image = np.rint(image*255).astype(np.uint8)
        if image.ndim == 3 and image.shape[2] == 3:
            image = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        return cv.resize(image, (384,216), interpolation=cv.INTER_LINEAR)

    def __call__(self, image):
        return self._extract(self._gray(image))

    def _extract(self, gray):
        points, descriptors = self.orb.detectAndCompute(gray, None)
        if descriptors is None:
            return _Landmarks(np.empty((0,2), np.float32), np.empty((0,32), np.uint8))
        xy = np.asarray([kp.pt for kp in points[:self.limit]], dtype=np.float32)
        return _Landmarks(xy, descriptors[:self.limit])

    def reinforce(self, image, original):
        """Augment a confirmed teaching view only. Keep the original coordinate frame."""
        cv = self.cv
        gray = self._gray(image)
        center = np.array([191.5,107.5])
        points, desc = [original.xy], [original.descriptors]
        remaining = self.limit
        # Two horizontal and two vertical foreshortenings, each with roll.
        for step, (sx,sy,angle) in enumerate(((.75,1.,-20),(1.,.75,20),
                                              (.75,1.,20),(1.,.75,-20))):
            mat = cv.getRotationMatrix2D(tuple(center), angle, 1.)
            mat[:,:2] *= [sx,sy]
            mat[:,2] = center - mat[:,:2] @ center
            warped = cv.warpAffine(gray, mat, (384,216), borderMode=cv.BORDER_REFLECT_101)
            view = self._extract(warped)
            if not len(view.xy):
                continue
            inv = cv.invertAffineTransform(mat)
            xy = (view.xy @ inv[:,:2].T + inv[:,2]).astype(np.float32)
            valid = ((xy >= (16,16)) & (xy < (368,200))).all(axis=1)
            previous = np.concatenate(desc)
            if len(previous):
                near = cv.BFMatcher(cv.NORM_HAMMING).match(view.descriptors,previous)
                for match in near:
                    if match.distance < 32:
                        valid[match.queryIdx] = False
            take = np.flatnonzero(valid)[:remaining//(4-step)]
            remaining -= len(take)
            points.append(xy[take])
            desc.append(view.descriptors[take])
        return _Landmarks(np.concatenate(points), np.concatenate(desc))


class _Demand:
    """Only cache abstentions. A skipped frame cannot repeat an earlier prediction."""
    def __init__(self, policy):
        self.policy = policy
        self.reset()

    def reset(self):
        self.anchor = None
        self.skipped = 0

    def reason(self, decision, features, stamp):
        if decision.reason == "layer_conflict":
            self.reset()
            return "conflict"
        if not decision.unknown:
            self.reset()
            if decision.confidence >= self.policy.min_global_confidence:
                return "global"
        elif (self.anchor is not None and self.skipped < self.policy.retry_frames
              and stamp - self.stamp <= 150_000_000):
            x = np.asarray(features, dtype=np.float64)
            if np.linalg.norm(x-self.anchor) <= .08 * self.norm:
                self.skipped += 1
                return "stable_miss"
        return "matched"

    def observe(self, decision, scores, features, stamp):
        self.reset()
        if (decision.unknown and decision.reason not in ("layer_conflict","local_conflict")
                and scores.max() == 0 and self.policy.retry_frames):
            self.anchor = np.array(features, dtype=np.float64, copy=True)
            self.norm = np.linalg.norm(self.anchor)
            self.stamp = stamp


def _support(query, template, *, overlap=False):
    """Count similarity inliers, optionally also testing a shared affine footprint."""
    if min(len(query.xy), len(template.xy)) < 4:
        return (0, 0) if overlap else 0
    cv = _cv()
    pairs = cv.BFMatcher(cv.NORM_HAMMING).knnMatch(query.descriptors, template.descriptors, k=2)
    ordinary = _inliers(query, template, pairs, False)
    if not overlap:
        return ordinary
    return ordinary, _inliers(query, template, pairs, True)


def _inliers(query, template, pairs, affine):
    chosen = {}
    limit, ratio = (72, .85) if affine else (60, .75)
    for first, second in pairs:
        if first.distance <= limit and first.distance < ratio * second.distance:
            j = first.trainIdx
            if j not in chosen or first.distance < chosen[j].distance:
                chosen[j] = first
    if len(chosen) < (6 if affine else 4):
        return 0
    a = query.xy[[m.queryIdx for m in chosen.values()]]
    b = template.xy[list(chosen)]
    cv = _cv()
    if affine:
        return _shared_support(cv, a, b)
    transform, mask = cv.estimateAffinePartial2D(a, b, method=cv.RANSAC,
                          ransacReprojThreshold=3., maxIters=128, confidence=.99, refineIters=0)
    if transform is None or not .5 <= np.linalg.norm(transform[0,:2]) <= 2.:
        return 0
    keep = mask.ravel().astype(bool)
    if keep.sum() < 4:
        return 0
    # Reject a lone repeated detail. Require spatial extent on both images.
    for xy in (a[keep], b[keep]):
        cells = (xy[:,0]//128) + 3*(xy[:,1]//72)
        if cells.min() == cells.max() or np.ptp(xy,axis=0).max() < 40:
            return 0
    return int(keep.sum())


def _shared_support(cv, a, b):
    """Bound the score by distinct inliers and the visible part of each frame."""
    mat, mask = cv.estimateAffine2D(a, b, method=cv.RANSAC, ransacReprojThreshold=3.,
                                    maxIters=256, confidence=.99, refineIters=5)
    if mat is None or not np.isfinite(mat).all():
        return 0
    linear = mat[:, :2]
    det = np.linalg.det(linear)
    hi, lo = np.linalg.svd(linear, compute_uv=False)
    if det <= 0 or lo < .45 or hi > 2.2 or hi > 1.8 * lo:
        return 0
    corners = np.array([[0,0],[384,0],[384,216],[0,216]], np.float32)
    warped = (corners @ linear.T + mat[:,2]).astype(np.float32)
    area, _ = cv.intersectConvexConvex(warped, corners)
    fraction = area / (384*216*max(1.,det))
    if fraction < .12:
        return 0
    residual = a @ linear.T + mat[:,2] - b
    valid = mask.ravel().astype(bool) & (np.sum(residual**2,axis=1) <= 9.)
    n = int(valid.sum())
    if n < 6 or n < .3 * len(a):
        return 0
    for xy in (a[valid], b[valid]):
        if (np.ptp(xy,axis=0).max() < 40 or
                cv.contourArea(cv.convexHull(xy.astype(np.float32))) < 400):
            return 0
    # Limited compensation for points outside the common field of view.
    return min(len(a), n / max(.75, fraction))

