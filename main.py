import cv2
import numpy as np

def map_confidence_to_epsilon(conf, eps_min, eps_max, skew=2.0):
    return eps_min + ((1.0 - conf) ** skew) * (eps_max - eps_min)

def adaptive_rdp(points, conf, eps_min=2.0, eps_max=25.0, skew=2.0):
    def blended_eps(c, curvature, e0, e1):
        w = curvature / (curvature + 1e-9)
        c = np.clip(c, 0, 1)
        t = (1 - c) * w
        return e0 + t * (e1 - e0)

    def local_curvature(pts, i):
        p0 = np.array(pts[i - 1])
        p1 = np.array(pts[i])
        p2 = np.array(pts[i + 1])
        v1 = p1 - p0
        v2 = p2 - p1
        n1 = np.linalg.norm(v1)
        n2 = np.linalg.norm(v2)
        if n1 == 0 or n2 == 0:
            return 0
        cosang = np.dot(v1, v2) / (n1 * n2)
        cosang = np.clip(cosang, -1, 1)
        return np.pi - np.arccos(cosang)

    def rdp_rec(pts, cs):
        if len(pts) < 3:
            return pts

        a = np.array(pts[0], float)
        b = np.array(pts[-1], float)
        ab = b - a
        ab2 = np.dot(ab, ab)

        if ab2 == 0:
            return [pts[0], pts[-1]]

        ps = np.array(pts[1:-1], float)
        ap = ps - a
        t = np.sum(ap * ab, axis=1) / ab2
        t = np.clip(t, 0, 1)
        proj = a + t[:, None] * ab
        d = np.linalg.norm(ps - proj, axis=1)
        idx = int(np.argmax(d))
        maxd = float(d[idx])
        c = float(cs[idx + 1])
        curv = local_curvature(pts, idx + 1)
        local_eps = blended_eps(c, curv, eps_min, eps_max, skew)

        if maxd > local_eps:
            left = rdp_rec(pts[: idx + 2], cs[: idx + 2])
            right = rdp_rec(pts[idx + 1 :], cs[idx + 1 :])
            return left[:-1] + right
        return [pts[0], pts[-1]]
    return rdp_rec(points, conf)


def polygonize_with_confidence(mask, conf_map, eps_min=2.0, eps_max=25.0, double_coordinates=False, offset=[0, 0], skew=2.0):
    contours, hierarchy = cv2.findContours(mask.astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    hierarchy = hierarchy[0] if hierarchy is not None else []
    scale = 2 if double_coordinates else 1
    contour_info = []
    for idx, contour in enumerate(contours):
        if len(contour) < 3:
            continue
        ys = contour[:,0,1]
        xs = contour[:,0,0]
        cs = conf_map[ys, xs].astype(float).tolist()
        pts = contour[:,0,:].tolist()
        approx = adaptive_rdp(pts, cs, eps_min, eps_max, skew)
        if len(approx) < 3:
            continue
        parent_idx = hierarchy[idx][3] if len(hierarchy) > idx else -1
        contour_info.append({
            "idx": idx,
            "polygon": [[int(x * scale + offset[0]), int(y * scale + offset[1])] for x, y in approx],
            "parent": parent_idx
        })

    exterior_map = {}
    for item in contour_info:
        if item["parent"] == -1:
            exterior_map[item["idx"]] = {"exterior": item["polygon"], "interior": []}
    for item in contour_info:
        p = item["parent"]
        if p in exterior_map:
            exterior_map[p]["interior"].append(item["polygon"])

    result = list(exterior_map.values())
    return result

if __name__ == "__main__":
    skew = 2.0
    eps_min = 2.0
    eps_max = 25.0
    conf_map = cv2.imread("conf_map.png", cv2.IMREAD_GRAYSCALE)
    mask = conf_map > 0.5
    result = polygonize_with_confidence(mask, conf_map, eps_min=eps_min, eps_max=eps_max, double_coordinates=False, offset=[0, 0], skew=skew)
    print(result)