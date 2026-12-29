"""Harris corner detection (our own implementation) and matching, compared with SIFT.

Techniques used: feature detection, Harris corner detector, Sobel gradients,
Gaussian filter, projection (fundamental matrix for checking matches).
"""
import cv2
import numpy as np


def harris_response(gray, k=0.04, sigma=1.5):
    """Harris corner response R = det(M) - k * trace(M)^2 for every pixel.

    M is the structure tensor: products of Sobel gradients, smoothed with a
    Gaussian window."""
    gray = gray.astype(np.float32) / 255.0
    ix = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    iy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    sxx = cv2.GaussianBlur(ix * ix, (0, 0), sigma)
    syy = cv2.GaussianBlur(iy * iy, (0, 0), sigma)
    sxy = cv2.GaussianBlur(ix * iy, (0, 0), sigma)
    det = sxx * syy - sxy * sxy
    trace = sxx + syy
    return det - k * trace * trace


def harris_corners(gray, max_corners=2000, rel_threshold=0.01, nms_size=7):
    """Corner locations (x, y) after thresholding and non-maximum suppression."""
    r = harris_response(gray)
    dilated = cv2.dilate(r, np.ones((nms_size, nms_size), np.uint8))
    mask = (r == dilated) & (r > rel_threshold * r.max())
    ys, xs = np.nonzero(mask)
    order = np.argsort(-r[ys, xs])[:max_corners]
    return np.stack([xs[order], ys[order]], axis=1).astype(np.float32)


def _describe(gray, points):
    """SIFT descriptors at given points, so Harris vs SIFT differ only in the detector."""
    kps = [cv2.KeyPoint(float(x), float(y), 16) for x, y in points]
    sift = cv2.SIFT_create()
    kps, desc = sift.compute(gray, kps)
    return kps, desc


def detect(gray, method="harris"):
    if method == "harris":
        return _describe(gray, harris_corners(gray))
    if method == "sift":
        return cv2.SIFT_create(nfeatures=2000).detectAndCompute(gray, None)
    raise ValueError(method)


def match(desc1, desc2, ratio=0.75):
    """Nearest-neighbour matching with Lowe's ratio test."""
    if desc1 is None or desc2 is None or len(desc1) < 2 or len(desc2) < 2:
        return []
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(desc1, desc2, k=2)
    return [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < ratio * n.distance]


def compare(img1, img2, method="harris", return_matches=False):
    """Detect, match and count geometrically correct (inlier) matches using a
    RANSAC fundamental matrix."""
    g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    k1, d1 = detect(g1, method)
    k2, d2 = detect(g2, method)
    matches = match(d1, d2)
    inlier_matches = []
    if len(matches) >= 8:
        p1 = np.float32([k1[m.queryIdx].pt for m in matches])
        p2 = np.float32([k2[m.trainIdx].pt for m in matches])
        _, mask = cv2.findFundamentalMat(p1, p2, cv2.FM_RANSAC, 1.0, 0.99)
        if mask is not None:
            inlier_matches = [m for m, keep in zip(matches, mask.ravel()) if keep]
    result = {
        "method": method,
        "keypoints": (len(k1), len(k2)),
        "matches": len(matches),
        "inliers": len(inlier_matches),
        "inlier_ratio": len(inlier_matches) / len(matches) if matches else 0.0,
    }
    if return_matches:
        result["vis"] = (k1, k2, inlier_matches)
    return result


def draw_inliers(img1, img2, vis, max_lines=150):
    """Side-by-side image with the inlier matches drawn as lines."""
    k1, k2, inliers = vis
    return cv2.drawMatches(img1, k1, img2, k2, inliers[:max_lines], None,
                           matchColor=(0, 255, 0), flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
