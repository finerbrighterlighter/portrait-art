"""Skeleton -> polylines -> smooth SVG strokes."""
import numpy as np, cv2

NB = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

def polylines(sk):
    """Walk a 1-px skeleton into polylines (lists of (x, y)). Splits at junctions."""
    sk = (sk > 0).astype(np.uint8); H, W = sk.shape
    pad = np.pad(sk, 1)
    deg = sum(np.roll(np.roll(pad, -dy, 0), -dx, 1) for dy, dx in NB)[1:-1, 1:-1] * sk
    seen = np.zeros_like(sk, bool); out = []
    def walk(y, x):
        path = [(x, y)]; seen[y, x] = True
        while True:
            nxt = None
            for dy, dx in NB:
                yy, xx = y + dy, x + dx
                if 0 <= yy < H and 0 <= xx < W and sk[yy, xx] and not seen[yy, xx]:
                    nxt = (yy, xx); break
            if nxt is None:
                return path
            y, x = nxt; seen[y, x] = True; path.append((x, y))
            if deg[y, x] >= 3:
                return path
    starts = list(zip(*np.nonzero((deg == 1) | (deg >= 3))))
    for y, x in starts:
        if seen[y, x] and deg[y, x] < 3:
            continue
        for dy, dx in NB:
            yy, xx = y + dy, x + dx
            if 0 <= yy < H and 0 <= xx < W and sk[yy, xx] and not seen[yy, xx]:
                seen[y, x] = True
                out.append([(x, y)] + walk(yy, xx))
    for y, x in zip(*np.nonzero(sk & ~seen)):  # loops
        if not seen[y, x]:
            out.append(walk(y, x))
    return [np.array(p, float) for p in out if len(p) >= 2]

def rdp(p, eps):
    if len(p) < 3:
        return p
    a, b = p[0], p[-1]; ab = b - a; n = np.hypot(*ab) or 1
    d = np.abs(np.cross(ab, p - a)) / n; i = int(np.argmax(d))
    if d[i] > eps:
        return np.vstack([rdp(p[: i + 1], eps)[:-1], rdp(p[i:], eps)])
    return np.array([a, b])

def smooth_d(p):
    p = [tuple(x) for x in p]
    if len(p) == 2:
        return f"M{p[0][0]:.1f},{p[0][1]:.1f}L{p[1][0]:.1f},{p[1][1]:.1f}"
    q = [p[0]] + p + [p[-1]]; d = f"M{q[1][0]:.1f},{q[1][1]:.1f}"
    for i in range(1, len(q) - 2):
        p0, p1, p2, p3 = q[i - 1], q[i], q[i + 1], q[i + 2]
        c1 = (p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6); c2 = (p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6)
        d += f"C{c1[0]:.1f},{c1[1]:.1f} {c2[0]:.1f},{c2[1]:.1f} {p2[0]:.1f},{p2[1]:.1f}"
    return d

def length(p):
    return float(np.hypot(*np.diff(p, axis=0).T).sum())

def stroke_group(lines_mask, region, min_len, width, colour, eps=1.2, opacity=1.0, piece_min=0.0):
    """lines_mask -> skeleton -> polylines; keep those with length >= min_len[region of start]."""
    sk = (cv2.ximgproc.thinning((lines_mask > 0).astype(np.uint8) * 255) > 0).astype(np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(sk, connectivity=8)
    ok = np.zeros(n, bool)
    for i in range(1, n):
        ys, xs = np.nonzero(cc == i) if st[i, 4] < 4000 else (None, None)
        if ys is None:
            ok[i] = True; continue
        r = int(np.bincount(region[ys, xs]).argmax())
        ok[i] = st[i, 4] >= min_len.get(r, 9999)
    sk = ok[cc] & (sk > 0)
    ds = [smooth_d(rdp(pl, eps)) for pl in polylines(sk) if length(pl) >= piece_min]
    if not ds:
        return ""
    return f'<path fill="none" stroke="{colour}" stroke-width="{width:.1f}" stroke-linecap="round" stroke-linejoin="round" opacity="{opacity}" d="{"".join(ds)}"/>'
