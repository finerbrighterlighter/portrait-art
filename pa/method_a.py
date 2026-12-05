"""Method A: semantic flat illustration.
class masks -> per-class tones (k-means on a smoothed photo, features inpainted out of the skin) -> potrace layers,
then eyes, brows, nose and lips drawn from the 478 face landmarks.
Usage: python -m pa.method_a src/photo [--tag NAME] [key=value ...]  (params below)"""
import sys, json
from pathlib import Path
import numpy as np, cv2
from sklearn.cluster import KMeans
from pa.measure import measure, ROOT
from pa.trace import layer

P = dict(k_bg=10, k_hair=2, k_face=2, k_body=3, k_clothes=3, k_others=3, bg_sigma=60, bg_r=0.45, skin_d=15,
         island=0.0012, smooth=1.25, eye_white="#f6f1ea", line_w=0.055, lip_sat=1.15, feat=1, nose=1, blush=0.0,
         hair_tones=2, face_light=1.0, bg_alpha=1.0, band_sigma=0.03, warm_a=1.0, warm_b=5.0, brow_thin=0.7, bg_smooth=5, lip_mix=0.4, lip_op=0.8, mat_k=6, mat_de=16, skin_L=1.0, skin_Ladd=18, shadow_d=18, eye_scale=1.0, crease=1, nostril=0.08, hair_px=1, hair_reach=0.18, hair_dL=55, hair_loc=8, wisp_min=25, hair_smooth=0.9, iris=1.25, brow_L=22, mouth_w=0.8, ink=1, ink_sigma=1.4, ink_eps=0.01, ink_min=40, ink_face=1, sheen=1, clean_bm=2, face_allow=0.12, ink_w=2.6, ink_len=12, len_hair=0.1, len_face=0.07, len_clothes=0.5, skin_Lmin=170, skin_sat=0.82, cloth_sigma=2.2, chroma=1.25, bg=1, bg_island=1.5, bg_ink=1, bg_ink_sigma=1.8, bg_ink_len=0.45, bg_ink_op=0.35, ink_op=0.85, outline=4)

EYE = {"a": [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7],
       "b": [263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249]}
LID = {"a": [33, 246, 161, 160, 159, 158, 157, 173, 133], "b": [263, 466, 388, 387, 386, 385, 384, 398, 362]}
IRIS = {"a": (468, [469, 470, 471, 472]), "b": (473, [474, 475, 476, 477])}
BROW = {"a": [70, 63, 105, 66, 107, 55, 65, 52, 53, 46], "b": [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]}
LIP_OUT = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]
LIP_IN_UP = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308]
NOSE = [98, 97, 2, 326, 327]

hexc = lambda c: "#%02x%02x%02x" % tuple(int(np.clip(v, 0, 255)) for v in c)

CHROMA = [1.0]

def lab2rgb(c):
    c = np.array(c, float); c[1:] = 128 + (c[1:] - 128) * CHROMA[0]
    return cv2.cvtColor(np.uint8([[np.clip(c, 0, 255)]]), cv2.COLOR_LAB2RGB)[0, 0]

def curve(pts, closed=False):
    """Catmull-Rom through points -> SVG cubic path."""
    p = [tuple(x) for x in pts]
    p = (p[-1:] + p + p[:2]) if closed else ([p[0]] + p + [p[-1]])
    d = f"M{p[1][0]:.1f},{p[1][1]:.1f}"
    for i in range(1, len(p) - 2):
        p0, p1, p2, p3 = p[i - 1], p[i], p[i + 1], p[i + 2]
        c1 = (p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6); c2 = (p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6)
        d += f" C{c1[0]:.1f},{c1[1]:.1f} {c2[0]:.1f},{c2[1]:.1f} {p2[0]:.1f},{p2[1]:.1f}"
    return d + (" Z" if closed else "")

def clean(m, area):
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, cc, st, _ = cv2.connectedComponentsWithStats(m)
    keep = np.zeros(n, bool); keep[1:] = st[1:, 4] >= area
    return keep[cc].astype(np.uint8)

def absorb(lbl, valid, area):
    """Relabel connected pieces smaller than area to the most common label around them (no holes)."""
    lbl = lbl.copy()
    for _ in range(2):
        changed = False
        for v in np.unique(lbl[valid]):
            n, cc, st, _ = cv2.connectedComponentsWithStats(((lbl == v) & valid).astype(np.uint8), connectivity=4)
            for i in np.nonzero(st[1:, 4] < area)[0] + 1:
                x, y, w, h, _ = st[i]; x0, y0 = max(0, x - 2), max(0, y - 2)
                sub = cc[y0:y + h + 2, x0:x + w + 2] == i
                ring = cv2.dilate(sub.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~sub
                nb = lbl[y0:y + h + 2, x0:x + w + 2][ring & valid[y0:y + h + 2, x0:x + w + 2]]
                nb = nb[nb != v]
                if len(nb):
                    lbl[y0:y + h + 2, x0:x + w + 2][sub] = np.bincount(nb).argmax(); changed = True
        if not changed:
            break
    return lbl

def tones(lab, mask, k, area):
    """k tones inside mask: returns base colour, [(colour, mask)] for the other tones (drawn over the base)."""
    px = lab[mask > 0].astype(np.float32)
    if len(px) < 50:
        return None, []
    k = max(1, min(k, len(px) // 200)); wv = np.array([0.6, 1.7, 1.7], np.float32)
    km = KMeans(k, n_init=3, random_state=0).fit((px * wv)[:: max(1, len(px) // 30000)])
    pred = km.predict(px * wv)
    km.cluster_centers_ = np.array([px[pred == i].mean(0) if (pred == i).any() else km.cluster_centers_[i] / wv for i in range(k)])
    lbl = np.full(mask.shape, 255, np.uint8); lbl[mask > 0] = pred
    lbl = cv2.medianBlur(lbl, 7)
    lbl = absorb(lbl, (mask > 0) & (lbl != 255), area)
    counts = [int((lbl == i).sum()) for i in range(k)]; base = int(np.argmax(counts))
    rest = []
    for i in np.argsort(-km.cluster_centers_[:, 0]):  # light to dark: shadows last, on top
        if i == base:
            continue
        m = ((lbl == i) & (mask > 0)).astype(np.uint8)
        if m.sum():
            rest.append((km.cluster_centers_[i], m))
    rest.sort(key=lambda t: -t[0][0])
    return km.cluster_centers_[base], rest

def skin_fix(c, p, lift=0.0):
    """Illustration skin: a bit lighter and warmer than the photo average (Lab, OpenCV 8-bit scale)."""
    a = 128 + (c[1] - 128) * p["skin_sat"] + p["warm_a"]; b = 128 + (c[2] - 128) * p["skin_sat"] + p["warm_b"]
    return np.array([c[0] * p["skin_L"] + p["skin_Ladd"] + lift, a, b])

def bands(lab, mask, k, sigma, area, warm=(0, 0)):
    """Cel shading: smooth L inside the mask, cut into k nested bands at quantiles.
    Returns base colour and [(colour, mask)] darker bands, each nested inside the previous one."""
    m = mask > 0
    if m.sum() < 100:
        return None, []
    L = lab[..., 0].astype(np.float32)
    w = cv2.GaussianBlur(m.astype(np.float32), (0, 0), sigma) + 1e-6
    Ls = cv2.GaussianBlur(L * m, (0, 0), sigma) / w
    qs = np.quantile(Ls[m], np.linspace(0, 1, k + 1)[1:-1])[::-1]  # thresholds high -> low
    def col(sel):
        c = lab[sel].reshape(-1, 3).astype(np.float32).mean(0); return c + [0, warm[0], warm[1]]
    base = col(m & (Ls >= qs[0])) if k > 1 else col(m)
    rest = []
    for q in qs:
        b = clean(m & (Ls < q), area)
        if b.any():
            rest.append((col(b > 0), b))
    return base, rest

def materials(lab, mask, kmax, merge_de, area):
    """Split a class into colour materials (k-means in Lab, near clusters merged). Returns masks, largest first."""
    m = mask > 0; px = lab[m].astype(np.float32)
    if len(px) < 200 or kmax <= 1:
        return [m.astype(np.uint8)]
    wv = np.array([0.3, 2.0, 2.0], np.float32)
    km = KMeans(kmax, n_init=3, random_state=0).fit((px * wv)[:: max(1, len(px) // 30000)])
    c = km.cluster_centers_; parent = list(range(kmax))
    def f(i):
        while parent[i] != i: i = parent[i]
        return i
    for i in range(kmax):
        for j in range(i + 1, kmax):
            if np.linalg.norm(c[i] - c[j]) < merge_de: parent[f(j)] = f(i)
    lbl = np.full(m.shape, 255, np.uint8); lbl[m] = np.array([f(x) for x in range(kmax)], np.uint8)[km.predict(px * wv)]
    lbl = cv2.medianBlur(lbl, 5)
    lbl[m & (lbl == 255)] = np.array([f(x) for x in range(kmax)], np.uint8)[km.predict(px * wv)][(lbl[m] == 255)]
    lbl = absorb(lbl, m & (lbl != 255), area)
    out = [((lbl == g) & m).astype(np.uint8) for g in sorted(set(f(x) for x in range(kmax)))]
    out = [x for x in out if x.any()]
    return sorted(out, key=lambda x: -int(x.sum())) or [m.astype(np.uint8)]

def bands_abs(lab, mask, k, sigma, area, delta):
    """Shadows only where smoothed L is at least delta (then 2*delta, ...) below the median; base = the rest."""
    m = mask > 0
    L = lab[..., 0].astype(np.float32); w = cv2.GaussianBlur(m.astype(np.float32), (0, 0), sigma) + 1e-6
    Ls = cv2.GaussianBlur(L * m, (0, 0), sigma) / w; med = np.median(Ls[m])
    col = lambda sel: np.median(lab[sel].reshape(-1, 3).astype(np.float32), 0)
    base = col(m & (Ls > med - delta)); rest = []
    for i in range(1, k):
        b = clean(m & (Ls < med - i * delta), area)
        if b.any(): rest.append((col(b > 0), b))
    return base, rest

def bands_up(lab, mask, k, sigma, area):
    """Like bands, but base = darkest, lighter bands on top (hair highlights)."""
    m = mask > 0
    L = lab[..., 0].astype(np.float32); w = cv2.GaussianBlur(m.astype(np.float32), (0, 0), sigma) + 1e-6
    Ls = cv2.GaussianBlur(L * m, (0, 0), sigma) / w
    qs = np.quantile(Ls[m], np.linspace(0, 1, k + 1)[1:-1])
    col = lambda sel: lab[sel].reshape(-1, 3).astype(np.float32).mean(0)
    base = col(m & (Ls <= qs[0])) if k > 1 else col(m); rest = []
    for q in qs:
        b = clean(m & (Ls > q), area)
        if b.any(): rest.append((col(b > 0), b))
    return base, rest

def xdog(gray, sigma, k=1.6, tau=0.98, eps=-0.02, phi=60.0):
    g = gray.astype(np.float32) / 255
    d = cv2.GaussianBlur(g, (0, 0), sigma) - tau * cv2.GaussianBlur(g, (0, 0), sigma * k)
    e = np.where(d >= eps, 1.0, 1.0 + np.tanh(phi * (d - eps)))
    return (e < 0.5).astype(np.uint8)

def build(src, **over):
    p = dict(P, **over); CHROMA[0] = p["chroma"]
    rgb, pts, conf, cat = measure(src); H, W = rgb.shape[:2]; A = H * W
    area = p["island"] * A
    sm = cv2.edgePreservingFilter(rgb, flags=1, sigma_s=p["bg_sigma"], sigma_r=p["bg_r"])
    # skin without features: inpaint eyes, brows, lips, then smooth hard
    feat = np.zeros((H, W), np.uint8)
    if pts is not None:
        iod = np.linalg.norm(pts[33] - pts[263])
        for poly in (EYE["a"], EYE["b"], BROW["a"], BROW["b"], LIP_OUT):
            cv2.fillPoly(feat, [pts[poly].astype(np.int32)], 1)
        feat = cv2.dilate(feat, np.ones((int(iod * .08) | 1,) * 2, np.uint8))
    skin_src = cv2.inpaint(rgb, feat, 5, cv2.INPAINT_TELEA) if feat.any() else rgb
    d = int(p["skin_d"])
    skin_sm = skin_src
    for _ in range(3):
        skin_sm = cv2.bilateralFilter(skin_sm, d, 25, d)
    lab_bg = cv2.cvtColor(sm, cv2.COLOR_RGB2LAB); lab_skin = cv2.cvtColor(skin_sm, cv2.COLOR_RGB2LAB)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">']
    # background
    bg = (cat == 0).astype(np.uint8)
    lab_bgs = cv2.cvtColor(cv2.GaussianBlur(sm, (0, 0), p["bg_smooth"]), cv2.COLOR_RGB2LAB)
    if p["bg"]:
        base, rest = tones(lab_bgs, np.ones((H, W), np.uint8), p["k_bg"], area * p["bg_island"])
        out.append(f'<rect width="{W}" height="{H}" fill="{hexc(lab2rgb(base))}"/>')
        for c, m in rest:
            out.append(layer(m, hexc(lab2rgb(c)), smooth=p["smooth"], turd=int(area)))
    # person classes: clothes, others, body skin, face skin, hair
    labr = cv2.cvtColor(sm, cv2.COLOR_RGB2LAB).astype(np.float32)
    sk = np.isin(cat, [2, 3])
    if sk.any():
        chroma = np.hypot(labr[..., 1] - 128, labr[..., 2] - 128)
        Lmed = np.median(labr[..., 0][sk]); cmed = np.median(chroma[sk])
        white = sk & (chroma < cmed * 0.55) & (labr[..., 0] > Lmed + 12)
        if pts is not None:
            fm = np.zeros(cat.shape, np.uint8); cv2.fillConvexPoly(fm, cv2.convexHull(pts.astype(np.int32)), 1); white &= fm == 0
        white = clean(white, area * 0.2) > 0
        cat = cat.copy(); cat[white] = 4
    hair_up = None
    if p["hair_px"]:
        hm = (cat == 1).astype(np.uint8)
        if hm.sum() > 200:
            fw = np.sqrt(hm.sum())
            Lr = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
            loc = Lr - cv2.GaussianBlur(Lr, (0, 0), 6)
            ring = cv2.dilate(hm, np.ones((int(fw * p["hair_reach"]) | 1,) * 2, np.uint8)) & (cat != 3) & (cat != 2)
            cand = ((Lr < np.median(Lr[hm > 0]) + p["hair_dL"]) & (loc < -p["hair_loc"]) & (ring > 0)).astype(np.uint8)
            touch = cv2.dilate(hm, np.ones((5, 5), np.uint8))
            n, cc, st, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
            keep = np.zeros(n, bool)
            for i in range(1, n):
                x, y, w, h, a = st[i]
                if a >= p["wisp_min"] and (max(w, h) >= fw * 0.08) and touch[cc == i].any():
                    keep[i] = True
            wisps = keep[cc].astype(np.uint8)
            cat = cat.copy(); cat[(wisps > 0) & (cat == 0)] = 1
    spec = [(4, "k_clothes", lab_bg), (5, "k_others", lab_bg), (2, "k_body", lab_skin), (3, "k_face", lab_skin), (1, "k_hair", lab_bg)]
    fm = cat == 3
    lift = max(0.0, p["skin_Lmin"] - (np.median(lab_skin[..., 0][fm]) + p["skin_Ladd"])) if fm.any() else 0.0
    colours = {}
    for c, key, lab in spec:
        m = (cat == c).astype(np.uint8) if c == 1 else clean(cat == c, area)
        if c in (2, 3):  # skin areas swallow the facial features
            m = clean((cat == c) | ((feat > 0) & (cat != 1)), area) if c == 3 else m
        if not m.any():
            continue
        mats = materials(lab, m, p["mat_k"] if c in (4, 5) else 1, p["mat_de"], area * 0.3)
        if c in (4, 5):  # colour each separate piece of a material on its own (cap vs shoes)
            split = []
            for mm in mats:
                n, cc, st, _ = cv2.connectedComponentsWithStats(mm.astype(np.uint8))
                big = [i for i in range(1, n) if st[i, 4] >= area * 0.15]
                if len(big) <= 1:
                    split.append(mm); continue
                for i in big:
                    split.append((cc == i).astype(np.uint8))
            mats = sorted(split, key=lambda x: -int(x.sum()))
        first = True
        for mm in mats:
            size = np.sqrt(mm.sum())
            sig = max(3, size * p["band_sigma"])
            if c == 1:
                core = cv2.erode(mm, np.ones((9, 9), np.uint8))
                base, rest = np.quantile(lab[core > 0 if core.any() else mm > 0].astype(np.float32), 0.3, axis=0), []
            elif c in (2, 3):
                base, rest = bands_abs(lab, mm, p[key], sig, area * 0.3, p["shadow_d"])
            else:
                base, rest = bands(lab, mm, p[key], sig, area * 0.3)
            if base is None:
                continue
            if c in (2, 3):
                base = skin_fix(base, p, lift); rest = [(skin_fix(cc, p, lift), b) for cc, b in rest]
            if first:
                colours[c] = base
                if c == 1:
                    up = cv2.resize(m * 255, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR) > 110
                    out.append('<g transform="scale(0.5)">' + layer(up.astype(np.uint8), hexc(lab2rgb(base)), smooth=p["hair_smooth"], turd=12, opt=0.4) + '</g>')
                else:
                    out.append(layer(cv2.dilate(m, np.ones((3, 3), np.uint8)), hexc(lab2rgb(base)), smooth=p["smooth"], turd=int(area * .3)))
                first = False
            else:
                out.append(layer(mm, hexc(lab2rgb(base)), smooth=p["smooth"], turd=int(area * .1)))
            for col, b in rest:
                out.append(layer(b, hexc(lab2rgb(col)), smooth=p["smooth"], turd=int(area * .1)))
    if p["bg_ink"] and p["bg"]:
        from pa.strokes import stroke_group
        g2 = cv2.cvtColor(sm, cv2.COLOR_RGB2GRAY)
        bl = xdog(g2, p["bg_ink_sigma"], eps=0.01) & (cv2.erode((cat == 0).astype(np.uint8), np.ones((9, 9), np.uint8)))
        u0 = np.linalg.norm(pts[33] - pts[263]) if pts is not None else 0.03 * max(H, W)
        out.append(stroke_group(bl, cat, {0: p["bg_ink_len"] * u0}, 1.6 * np.sqrt(H * W) / 1250, "#1c2430", opacity=p["bg_ink_op"]))
    if p["ink"]:
        gray = cv2.cvtColor(cv2.bilateralFilter(rgb, 9, 30, 7), cv2.COLOR_RGB2GRAY)
        u = np.linalg.norm(pts[33] - pts[263]) if pts is not None else 146.0
        sg = float(np.clip(p["ink_sigma"] * np.sqrt(u / 146.0), 1.3, 3.5))
        lines = xdog(gray, sg, eps=p["ink_eps"])
        cl = xdog(gray, sg * p["cloth_sigma"], eps=p["ink_eps"])
        lines = np.where(np.isin(cat, [4]), cl, lines).astype(np.uint8)
        where = np.isin(cat, [1, 4, 5] + ([2, 3] if p["ink_face"] else [])).astype(np.uint8)
        where = cv2.dilate(where, np.ones((5, 5), np.uint8))
        lines = lines & where
        n, cc, st, _ = cv2.connectedComponentsWithStats(lines)
        keep = np.zeros(n, bool); keep[1:] = st[1:, 4] >= p["ink_min"]
        lines = keep[cc].astype(np.uint8)
        if pts is not None and p["face_allow"]:
            iod = np.linalg.norm(pts[33] - pts[263]); allow = np.zeros_like(lines)
            for poly in (EYE["a"], EYE["b"], BROW["a"], BROW["b"], LIP_OUT, [48, 64, 98, 97, 2, 326, 327, 294, 278, 6]):
                cv2.fillPoly(allow, [pts[poly].astype(np.int32)], 1)
            allow = cv2.dilate(allow, np.ones((int(iod * p["face_allow"]) | 1,) * 2, np.uint8))
            skin = np.isin(cat, [3]).astype(np.uint8)
            rim = skin - cv2.erode(skin, np.ones((int(iod * 0.12) | 1,) * 2, np.uint8))
            lines = lines & ~((skin > 0) & (allow == 0) & (rim == 0))
            if p["clean_bm"]:
                bm = np.zeros_like(lines)
                polys = {1: (BROW["a"], BROW["b"], LIP_OUT), 2: (BROW["a"], BROW["b"]), 3: (LIP_OUT,)}[p["clean_bm"]]
                for poly in polys:
                    cv2.fillPoly(bm, [pts[poly].astype(np.int32)], 1)
                bm = cv2.dilate(bm, np.ones((int(iod * 0.1) | 1,) * 2, np.uint8))
                lines = lines & (bm == 0)
        hair = colours.get(1, np.array([30, 128, 128])); inkc = hexc(lab2rgb(hair * [0.6, 1, 1]))
        if p["ink_w"]:
            from pa.strokes import stroke_group
            u = np.linalg.norm(pts[33] - pts[263]) if pts is not None else 0.03 * max(H, W)
            ml = {1: p["len_hair"] * u, 2: p["len_face"] * u, 3: p["len_face"] * u, 4: p["len_clothes"] * u, 5: p["len_clothes"] * u}
            wsc = np.sqrt(H * W) / 1250 * float(np.clip(u / 146.0, 0.45, 1.6)) ** 0.5
            out.append(stroke_group(lines, cat, ml, p["ink_w"] * wsc, inkc, opacity=p["ink_op"]))
        else:
            up = cv2.resize(lines * 255, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR) > 120
            out.append(f'<g transform="scale(0.5)" opacity="{p["ink_op"]}">' + layer(up.astype(np.uint8), inkc, smooth=1.0, turd=10, opt=0.4) + '</g>')
        if p["sheen"]:
            hl = xdog(255 - gray, sg, eps=p["ink_eps"]) & (cat == 1)
            n2, cc2, st2, _ = cv2.connectedComponentsWithStats(hl); k2 = np.zeros(n2, bool); k2[1:] = st2[1:, 4] >= p["ink_min"]
            hl = cv2.resize(k2[cc2].astype(np.uint8) * 255, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR) > 120
            out.append('<g transform="scale(0.5)" opacity="0.55">' + layer(hl.astype(np.uint8), hexc(lab2rgb(hair + [45, 0, 6])), smooth=1.0, turd=10, opt=0.4) + '</g>')
        # silhouette outline of the person
        person = (cat != 0).astype(np.uint8)
        edge = person - cv2.erode(person, np.ones((p["outline"], p["outline"]), np.uint8)) if p["outline"] > 1 else None
        if edge is not None:
            out.append(layer(edge, hexc(lab2rgb(hair * [0.6, 1, 1])), smooth=1.0, turd=20, extra='opacity="0.9"'))
    if pts is not None and p["feat"]:
        out += features(rgb, pts, colours, p)
    out.append("</svg>")
    return "\n".join(out)

def features(rgb, pts, colours, p):
    iod = np.linalg.norm(pts[33] - pts[263]); lw = p["line_w"] * iod
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    hair = colours.get(1, np.array([30, 128, 128])); dark = hexc(lab2rgb(hair * [0.8, 1, 1]))
    skin = colours.get(3, np.array([170, 140, 145]))
    o = []
    # yaw: compare eye widths; skip a strongly foreshortened eye
    wa, wb = np.linalg.norm(pts[33] - pts[133]), np.linalg.norm(pts[263] - pts[362])
    show = {"a": wa > 0.45 * wb, "b": wb > 0.45 * wa}
    for s in "ab":
        if not show[s]:
            continue
        poly = pts[EYE[s]]; ctr = poly.mean(0); poly = ctr + (poly - ctr) * p["eye_scale"]
        c, ring = IRIS[s]; r = np.mean([np.linalg.norm(pts[i] - pts[c]) for i in ring])
        m = np.zeros(rgb.shape[:2], np.uint8); cv2.circle(m, tuple(pts[c].astype(int)), max(1, int(r)), 1, -1)
        iris = np.median(lab[m > 0], 0) if m.any() else np.array([40, 135, 140])
        iris = hexc(lab2rgb(iris * [0.75, 1, 1]))
        o.append(f'<clipPath id="eye{s}"><path d="{curve(poly, True)}"/></clipPath>')
        o.append(f'<path d="{curve(poly, True)}" fill="{p["eye_white"]}"/>')
        o.append(f'<g clip-path="url(#eye{s})"><circle cx="{pts[c][0]:.1f}" cy="{pts[c][1]:.1f}" r="{r*p["iris"]:.1f}" fill="{iris}"/>'
                 f'<circle cx="{pts[c][0]:.1f}" cy="{pts[c][1]:.1f}" r="{r*p["iris"]*0.5:.1f}" fill="#120d0c"/></g>')
        o.append(f'<circle cx="{pts[c][0]+r*0.35:.1f}" cy="{pts[c][1]-r*0.4:.1f}" r="{max(0.8, r*0.22):.1f}" fill="#ffffff"/>')
        lid = ctr + (pts[LID[s]] - ctr) * p["eye_scale"]
        ink_mode = p["ink_face"] and p["ink"]
        if not ink_mode:
            o.append(f'<path d="{curve(lid)}" fill="none" stroke="{dark}" stroke-width="{lw*1.1:.1f}" stroke-linecap="round"/>')
        if ink_mode and p["clean_bm"] not in (1, 2):
            continue
        cr = ctr + (pts[LID[s]] - ctr) * p["eye_scale"] * 1.35 + [0, -0.02 * iod]
        if p["crease"] and not ink_mode:
            o.append(f'<path d="{curve(cr[2:-1])}" fill="none" stroke="{hexc(lab2rgb(skin * [0.72, 1, 1]))}" stroke-width="{lw*0.6:.1f}" stroke-linecap="round" opacity=".8"/>')
        b = pts[BROW[s]]; up, lo = b[:5], b[5:][::-1]
        lo = up + (lo - up) * p["brow_thin"]; b = np.vstack([up, lo[::-1]])
        o.append(f'<path d="{curve(b, True)}" fill="{hexc(lab2rgb(hair + [p["brow_L"], 2, 4]))}"/>')
    if p["ink_face"] and p["ink"] and p["clean_bm"] not in (1, 3):
        return o
    if p["nose"] and not (p["ink_face"] and p["ink"]):
        sh = hexc(lab2rgb(skin * [0.82, 1, 1])); nd = hexc(lab2rgb(skin * [0.55, 1, 1]))
        ang = np.degrees(np.arctan2(*(pts[327] - pts[98])[::-1]))
        if p["nose"] >= 2:
            for wing in ([209, 49, 48, 64], [429, 279, 278, 294]):
                o.append(f'<path d="{curve(pts[wing])}" fill="none" stroke="{sh}" stroke-width="{lw*1.0:.1f}" stroke-linecap="round"/>')
        for a in (79, 309):
            c = pts[a]
            o.append(f'<ellipse cx="{c[0]:.1f}" cy="{c[1]:.1f}" rx="{iod*p["nostril"]:.1f}" ry="{iod*p["nostril"]*0.55:.1f}" fill="{nd}" transform="rotate({ang:.0f} {c[0]:.1f} {c[1]:.1f})"/>')
        o.append(f'<path d="{curve(pts[NOSE])}" fill="none" stroke="{sh}" stroke-width="{lw*1.2:.1f}" stroke-linecap="round"/>')
    m = np.zeros(rgb.shape[:2], np.uint8); cv2.fillPoly(m, [pts[LIP_OUT].astype(np.int32)], 1)
    lip = np.median(lab[m > 0], 0); lip = skin + (lip - skin) * p["lip_mix"]
    o.append(f'<path d="{curve(pts[LIP_OUT], True)}" fill="{hexc(lab2rgb(lip))}" opacity="{p["lip_op"]}"/>')
    if p["ink_face"] and p["ink"]:
        o.append(f'<path d="{curve(pts[LIP_IN_UP])}" fill="none" stroke="{hexc(lab2rgb(hair * [0.6, 1, 1]))}" stroke-width="{lw*0.75:.1f}" stroke-linecap="round" opacity="0.85"/>')
    else:
        o.append(f'<path d="{curve(pts[LIP_IN_UP])}" fill="none" stroke="{hexc(lab2rgb(lip * [0.72, 1, 1] + [0, 6, 0]))}" stroke-width="{lw*p["mouth_w"]:.1f}" stroke-linecap="round"/>')
    if p["blush"]:
        for i in (50, 280):
            o.append(f'<ellipse cx="{pts[i][0]:.1f}" cy="{pts[i][1]:.1f}" rx="{iod*.22:.1f}" ry="{iod*.12:.1f}" fill="#e8857a" opacity="{p["blush"]}"/>')
    return o

if __name__ == "__main__":
    src = Path(sys.argv[1]); tag = "A"; over = {}
    for a in sys.argv[2:]:
        if a.startswith("--tag="): tag = a[6:]
        else:
            k, v = a.split("="); over[k] = type(P[k])(v) if not isinstance(P[k], str) else v
    svg = build(src, **over)
    out = ROOT / "out" / f"{src.stem}_{tag}.svg"; out.write_text(svg); print(out, len(svg) // 1024, "KB")
