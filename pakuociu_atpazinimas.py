"""Vietinis nemokamas pakuočių vaizdų palyginimas. NĖRA klinikinė identifikacija."""
from pathlib import Path
import cv2
import numpy as np

CATALOG = (
    {"id":"amolytin", "name":"Amolytin", "strength":"30 mg", "form":"tabletės", "file":"amolytin_30mg_tabletes.jpg"},
    {"id":"olfen", "name":"Olfen", "strength":"75 mg/20 mg/2 ml", "form":"injekcinis tirpalas", "file":"olfen_75mg_20mg_2ml_injekcinis.jpg"},
)
TEMPLATE_DIR = Path(__file__).parent / "pakuociu_pavyzdziai"


def _image_features(img, orb):
    if img is None or min(img.shape[:2]) < 45:
        return (), None
    if max(img.shape[:2]) > 1600:
        f = 1600 / max(img.shape[:2])
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    return orb.detectAndCompute(gray, None)


def compare_image(image_bytes, templates_dir=TEMPLATE_DIR):
    """Returns a shortlist, never confirms drug identity. No network calls."""
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    query = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if query is None:
        raise ValueError("Nepavyko atidaryti nuotraukos. Bandykite JPG/PNG formatą.")
    orb = cv2.ORB_create(nfeatures=2200, scaleFactor=1.2, nlevels=8, fastThreshold=12)
    query_kp, query_desc = _image_features(query, orb)
    if query_desc is None:
        return []
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    results = []
    for item in CATALOG:
        template = cv2.imread(str(Path(templates_dir) / item['file']))
        if template is None:
            continue
        template_kp, template_desc = _image_features(template, orb)
        if template_desc is None:
            continue
        pairs = matcher.knnMatch(template_desc, query_desc, k=2)
        good = [a for p in pairs if len(p)==2 for a,b in [p] if a.distance < 0.74*b.distance and a.distance <= 65]
        if len(good) < 12:
            continue
        pts_a = np.float32([template_kp[m.queryIdx].pt for m in good]).reshape(-1,1,2)
        pts_b = np.float32([query_kp[m.trainIdx].pt for m in good]).reshape(-1,1,2)
        H, mask = cv2.findHomography(pts_a, pts_b, cv2.RANSAC, 4.5)
        if H is None or mask is None:
            continue
        inliers = int(mask.ravel().sum())
        ratio = inliers/len(good)
        if inliers < 12 or ratio < 0.42:
            continue
        # Validate that the reference rectangle maps to a plausible visible quadrilateral.
        h,w=template.shape[:2]
        corners=np.float32([[[0,0]],[[w,0]],[[w,h]],[[0,h]]])
        projected=cv2.perspectiveTransform(corners,H).reshape(-1,2)
        area=abs(cv2.contourArea(projected.astype(np.float32)))
        query_area=query.shape[0]*query.shape[1]
        if not np.isfinite(projected).all() or area < 0.012*query_area or area > 1.4*query_area:
            continue
        score=int(inliers)
        results.append({**{k:v for k,v in item.items() if k != 'file'},
                        "inliers":score, "consistent_fraction":round(ratio,2),
                        "state":"Vizualiai panaši pakuotė – būtina patvirtinti pagal užrašus"})
    return sorted(results, key=lambda x:x['inliers'],reverse=True)
