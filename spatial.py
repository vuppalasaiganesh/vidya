"""Derive visible relationships from boxes and optional calibrated depth."""
from itertools import combinations
from math import dist, isfinite


def scalar(v):
    return type(v) in (float, int) and -1e6 <= v <= 1e6 and isfinite(v)


def point(box, depth, camera):
    """Pinhole back-projection. Intrinsics are fractions of image width/height."""
    if camera is None or depth is None:
        return None
    if not isinstance(camera, dict) or set(camera) != {"fx", "fy", "cx", "cy"}:
        raise ValueError("Use normalized fx, fy, cx and cy")
    if (not all(scalar(v) for v in camera.values()) or
            min(camera["fx"], camera["fy"]) < .001 or not scalar(depth) or depth <= 0):
        raise ValueError("Invalid intrinsics or depth")
    x, y = box[:2]
    return [(x-camera["cx"])*depth/camera["fx"], (y-camera["cy"])*depth/camera["fy"], depth]


def relations(tracks, previous):
    visible = [t for t in tracks if not t["missing"]]
    old = {t["id"]: t for t in previous if not t["missing"]}
    pairs = []
    for a,b in combinations(sorted(visible, key=lambda t:t["id"]), 2):
        x,y,w,h = a["box"]
        u,v,r,s = b["box"]
        dx,dy = x-u, y-v
        tags = []
        if abs(dx) < (w+r)/2 and abs(dy) < (h+s)/2:
            tags.append("overlaps in image")
        if abs(dx) > .04:
            tags.append("left of" if dx < 0 else "right of")
        if abs(dy) > .04:
            tags.append("above" if dy < 0 else "below")
        row = dict(a=a["id"], b=b["id"], relations=tags)
        if a.get("xyz") and b.get("xyz"):
            pa,pb = a["xyz"], b["xyz"]
            row["meters"] = round(dist(pa,pb), 3)
            if abs(pa[2]-pb[2]) > .05:
                tags.append("in front of" if pa[2]<pb[2] else "behind")
        gap = dx*dx + dy*dy
        if a["id"] in old and b["id"] in old:
            before = dist(old[a["id"]]["box"][:2], old[b["id"]]["box"][:2])
            change = gap**.5 - before
            if abs(change) > .04:
                tags.append("approaching in image" if change < 0 else "separating in image")
        if tags or "meters" in row:
            pairs.append((gap, row))
    pairs.sort(key=lambda item:item[0])
    return [row for _, row in pairs[:32]]


def summary(state):
    rows = []
    for pair in state.get("relations", [])[:6]:
        facts = list(pair["relations"])
        if "meters" in pair:
            facts.append(f'{pair["meters"]} m from')
        rows.append(f'#{pair["a"]} {", ".join(facts)} #{pair["b"]}')
    return "; ".join(rows)
