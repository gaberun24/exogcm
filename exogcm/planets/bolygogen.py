#!/usr/bin/env python3
"""Bolygódomborzat-generátor könyvtár szilárd felszínű világokhoz (Hájas Gábor, 2026). A nevek és a megjegyzések
magyarok; az angol nyelvű felület és a fizikai skálázás a terrain.py-ban van.

Közös építőelemek egyenközű (equirectangular) rácson a gömbön, numpy-val.

- zaj: 3D Perlin-zaj (varrat nélkül a gömbön), fraktál (fBm), gerinces (ridged multifractal), koordináta-torzítás
- lemezek: véletlen lemezek a gömbön, mindegyik egy saját forgástengely (Euler-pólus) körül fordul; a határokon a
  relatív sebességből jön, hol van összenyomódás (hegylánc, árok), széthúzás (rift, óceánközépi hátság) vagy
  elcsúszás (törésvonal). A módszer: Cortial és mtsai 2019, „Procedural Tectonic Planets” (Eurographics).
- kráterek: méreteloszlás, komplex kráterprofil, régi (kopott) és fiatal kráterek
- kimenet: 16 bites magasságtérkép, albedótérkép, árnyékolt előnézet, gömbkép, lemeztérkép
"""

import math

import numpy as np
from PIL import Image, ImageDraw

GRAD = np.array([[1, 1, 0], [-1, 1, 0], [1, -1, 0], [-1, -1, 0], [1, 0, 1], [-1, 0, 1], [1, 0, -1], [-1, 0, -1],
                 [0, 1, 1], [0, -1, 1], [0, 1, -1], [0, -1, -1]], np.float32)


class Gomb:
    """Egyenközű rács egy R_km sugarú gömbön."""

    def __init__(self, R_km, W=4096, H=2048):
        self.R, self.W, self.H = R_km, W, H
        lat = (0.5 - (np.arange(H) + 0.5) / H) * math.pi
        lon = ((np.arange(W) + 0.5) / W - 0.5) * 2 * math.pi
        self.LON, self.LAT = np.meshgrid(lon.astype(np.float32), lat.astype(np.float32))
        self.X = np.cos(self.LAT) * np.cos(self.LON)
        self.Y = np.cos(self.LAT) * np.sin(self.LON)
        self.Z = np.sin(self.LAT)
        self.w = np.cos(self.LAT)                       # területsúly

    @property
    def kepont_km(self):
        return 2 * math.pi * self.R / self.W

    def atlag(self, A):
        return float((A * self.w).sum() / self.w.sum())

    def szoras(self, A):
        m = self.atlag(A)
        return float(np.sqrt(((A - m) ** 2 * self.w).sum() / self.w.sum()))


def irany(lat_fok, lon_fok):
    la, lo = math.radians(lat_fok), math.radians(lon_fok)
    return np.array([math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)])


# --- zaj ---------------------------------------------------------------------------------------------------------

def _hash(ix, iy, iz, mag):
    h = (ix * 73856093) ^ (iy * 19349663) ^ (iz * 83492791) ^ (mag * 2654435761)
    h &= 0xFFFFFFFF
    h ^= h >> 13
    h = (h * 1274126177) & 0xFFFFFFFF
    h ^= h >> 16
    return h


def perlin(x, y, z, mag):
    """3D Perlin-zaj (gradiens-zaj, Ken Perlin 2002-es simítással), kb. −1…1."""
    x0, y0, z0 = np.floor(x), np.floor(y), np.floor(z)
    fx, fy, fz = (x - x0).astype(np.float32), (y - y0).astype(np.float32), (z - z0).astype(np.float32)
    ix, iy, iz = x0.astype(np.int64), y0.astype(np.int64), z0.astype(np.int64)
    fade = lambda t: t * t * t * (t * (t * 6 - 15) + 10)
    u, v, w = fade(fx), fade(fy), fade(fz)

    def g(dx, dy, dz):
        gr = GRAD[_hash(ix + dx, iy + dy, iz + dz, mag) % 12]
        return gr[..., 0] * (fx - dx) + gr[..., 1] * (fy - dy) + gr[..., 2] * (fz - dz)

    lerp = lambda a, b, t: a + (b - a) * t
    x00 = lerp(g(0, 0, 0), g(1, 0, 0), u)
    x10 = lerp(g(0, 1, 0), g(1, 1, 0), u)
    x01 = lerp(g(0, 0, 1), g(1, 0, 1), u)
    x11 = lerp(g(0, 1, 1), g(1, 1, 1), u)
    return lerp(lerp(x00, x10, v), lerp(x01, x11, v), w)


def _darabolt(fn, *A, sor=256):
    ki = np.empty(A[0].shape, np.float32)
    for i in range(0, A[0].shape[0], sor):
        ki[i:i + sor] = fn(*(a[i:i + sor] for a in A))
    return ki


def fbm(X, Y, Z, oktavok, mag, kitevo=0.5, alap=1.7):
    """Fraktál Perlin-zaj: oktávonként kétszeres frekvencia, frek^-kitevő amplitúdó. kitevő = 0,5: a bolygók
    domborzatának teljesítménye fokszámonként kb. l⁻² (Mars, Föld, Vénusz) [fejből], egy oktávra ez l^-0,5 amplitúdó."""
    def fn(x, y, z):
        s = np.zeros(x.shape, np.float32)
        for k in range(oktavok):
            f = 2.0 ** k
            s += perlin(x * f * alap, y * f * alap, z * f * alap, mag + 31 * k) / f ** kitevo
        return s
    return _darabolt(fn, X, Y, Z)


def gerinces(X, Y, Z, oktavok, mag, alap=6.0, erosites=2.0):
    """Gerinces fraktál (Musgrave-féle ridged multifractal): éles gerincek, a mélyebb oktávok a gerincek mentén
    erősebbek. Kb. 0…1."""
    def fn(x, y, z):
        s = np.zeros(x.shape, np.float32)
        suly = np.ones(x.shape, np.float32)
        norma = 0.0
        for k in range(oktavok):
            f = 2.0 ** k
            n = 1 - np.abs(perlin(x * f * alap, y * f * alap, z * f * alap, mag + 47 * k))
            n = n * n * suly
            suly = np.clip(n * erosites, 0, 1)
            s += n / f ** 0.9
            norma += 1 / f ** 0.9
        return s / norma
    return _darabolt(fn, X, Y, Z)


def torzit(g, erosseg, mag, oktavok=4):
    """Koordináta-torzítás (domain warping): a pontokat egy simán változó zajmező mentén elmozdítja a gömbön,
    hogy a határok és alakzatok ne legyenek mértani formák."""
    dx = fbm(g.X, g.Y, g.Z, oktavok, mag + 101)
    dy = fbm(g.X, g.Y, g.Z, oktavok, mag + 202)
    dz = fbm(g.X, g.Y, g.Z, oktavok, mag + 303)
    X, Y, Z = g.X + erosseg * dx, g.Y + erosseg * dy, g.Z + erosseg * dz
    n = np.sqrt(X * X + Y * Y + Z * Z)
    return X / n, Y / n, Z / n


# --- lemezek -----------------------------------------------------------------------------------------------------

def lemezek(g, n, oceani_arany, mag, torzitas=0.12, sebesseg_cm=(2.0, 8.0), meretszoras=0.15):
    """Véletlen lemezek: n mag a gömbön, mindegyik pont a hozzá (torzított térben, súlyozva) legközelebbi maghoz
    tartozik; a súlyok (meretszoras) miatt a lemezek mérete változatos, mint a Földön (7 nagy és sok kicsi).
    Minden lemez egy véletlen tengely körül fordul, a legnagyobb felszíni sebessége sebesseg_cm (cm/év, mint a földi
    lemezeké). A lemezek egy része óceáni, amíg a területük el nem éri az oceani_arany-t.
    Visszaad: lemez (sajat), szomszéd, határtávolság (km), összenyomódás és elcsúszás sebessége a határon (cm/év),
    kontinentális arány (0 óceán … 1 kontinens, a határon simán átmenve), és a lemezek adatai."""
    rng = np.random.default_rng(mag)
    S = rng.normal(size=(n, 3))
    S /= np.linalg.norm(S, axis=1, keepdims=True)
    tengely = rng.normal(size=(n, 3))
    tengely /= np.linalg.norm(tengely, axis=1, keepdims=True)
    seb = rng.uniform(*sebesseg_cm, n)
    suly = rng.uniform(-meretszoras, meretszoras, n)
    Xw, Yw, Zw = torzit(g, torzitas, mag)
    sajat = np.empty(g.X.shape, np.int8)
    szomsz = np.empty(g.X.shape, np.int8)
    tav = np.empty(g.X.shape, np.float32)
    menti = np.empty(g.X.shape, np.float32)
    for i0 in range(0, g.H, 256):
        sl = slice(i0, i0 + 256)
        D = np.stack([Xw[sl] * S[k, 0] + Yw[sl] * S[k, 1] + Zw[sl] * S[k, 2] + suly[k] for k in range(n)])
        i = D.argmax(0)
        Di = np.take_along_axis(D, i[None], 0)[0]
        best = np.full(Di.shape, np.inf, np.float32)
        bj = np.zeros(Di.shape, np.int64)
        for k in range(n):
            nrm = np.linalg.norm(S[i] - S[k], axis=-1)
            dk = np.where(i == k, np.inf, (Di - D[k]) / np.maximum(nrm, 1e-9))
            jobb = dk < best
            best = np.where(jobb, dk, best)
            bj = np.where(jobb, k, bj)
        sajat[sl], szomsz[sl], tav[sl] = i, bj, best * g.R
        # a határ menti koordináta (szög a két mag tengelye körül), a két oldalon azonos bázissal
        lo, hi = np.minimum(i, bj), np.maximum(i, bj)
        a = S[lo] - S[hi]
        a /= np.linalg.norm(a, axis=-1, keepdims=True)
        ref = np.where(np.abs(a[..., 2:3]) < 0.9, np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]))
        b1 = np.cross(a, ref)
        b1 /= np.linalg.norm(b1, axis=-1, keepdims=True)
        b2 = np.cross(a, b1)
        Pw = np.stack([Xw[sl], Yw[sl], Zw[sl]], -1)
        menti[sl] = np.arctan2((Pw * b2).sum(-1), (Pw * b1).sum(-1))
    terulet = np.array([(g.w * (sajat == k)).sum() for k in range(n)]) / g.w.sum()
    kont = np.ones(n)
    for k in rng.permutation(n):
        if (terulet * (1 - kont)).sum() >= oceani_arany:
            break
        kont[k] = 0.0
    # a határ normálisa (a saját lemeztől a szomszéd felé), a sebességek a pontban
    P = np.stack([g.X, g.Y, g.Z], -1)
    d = S[szomsz] - S[sajat]
    d = d - (d * P).sum(-1, keepdims=True) * P
    nrm = d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-9)
    t = np.cross(P, nrm)
    v = lambda idx: seb[idx][..., None] * np.cross(tengely[idx], P)
    rel = v(sajat) - v(szomsz)
    ossze = (rel * nrm).sum(-1).astype(np.float32)          # >0: a két lemez egymás felé mozog
    csuszas = (rel * t).sum(-1).astype(np.float32)
    ki, kj = kont[sajat], kont[szomsz]
    C = np.where(ki == kj, ki, 0.5 + (ki - 0.5) * np.tanh(tav / 150.0)).astype(np.float32)
    adat = [dict(mag=S[k].tolist(), tengely=tengely[k].tolist(), seb_cm_ev=float(seb[k]), terulet=float(terulet[k]),
                 tipus="kontinentális" if kont[k] else "óceáni") for k in range(n)]
    return dict(sajat=sajat, szomsz=szomsz, tav=tav, menti=menti, ossze=ossze, csuszas=csuszas, C=C, kont=kont, adat=adat)


def tektonika(g, L, p, mag):
    """Domborzat a lemezhatárokból (km). p: Hb (a hegyláncok magassága, km), arok (mélységi árok, km), oceani_mely
    (az óceáni lemezek mélysége, km), c_ref (cm/év: ekkora összenyomódás ad teljes magasságot), keresztben és hosszant
    (a gerincek hullámhossza a határra merőlegesen és vele párhuzamosan, km)."""
    d, s = L["tav"], L["ossze"] / p["c_ref"]
    ki, kj = L["kont"][L["sajat"]], L["kont"][L["szomsz"]]
    kont_kont, oc_oc = (ki == 1) & (kj == 1), (ki == 0) & (kj == 0)
    m = np.sqrt(np.clip(s, 0, 1.5))                 # már kis összenyomódás is hegyet emel, a nagy szélesebbet
    k = np.clip(-s, 0, 1.5)
    T = -p["oceani_mely"] * (1 - L["C"])
    hegy = np.zeros_like(d)
    hegy += np.where(kont_kont, m * np.exp(-(d / (220 + 180 * m)) ** 2), 0)                         # ütköző kontinensek
    hegy += np.where((ki == 1) & (kj == 0), m * np.exp(-((d - 220) / (130 + 90 * m)) ** 2), 0)      # szárazföldi ív (Andok)
    felul = L["sajat"] < L["szomsz"]
    hegy += np.where(oc_oc & felul, 0.5 * m * np.exp(-((d - 60) / 40) ** 2), 0)                      # szigetív
    T -= np.where(((ki == 0) & (kj == 1)) | (oc_oc & ~felul), p["arok"] * m * np.exp(-((d - 60) / 45) ** 2), 0)
    # Hegyek: gerinces zaj a határhoz igazított koordinátákban, a határ mentén megnyújtva (keresztben p["keresztben"],
    # hosszanti irányban p["hosszant"] km a hullámhossz): így a gerincek a lánccal párhuzamosan futnak, mint a gyűrt
    # hegységekben. A határ menti szöget körre képezzük (cos, sin), így nincs varrat.
    lo = np.minimum(L["sajat"], L["szomsz"]).astype(np.float32)
    hi = np.maximum(L["sajat"], L["szomsz"]).astype(np.float32)
    ds = np.where(L["sajat"] == lo, d, -d)
    ux = ds / p["keresztben"] + 17.3 * lo + 3.1 * hi
    uy = g.R * np.cos(L["menti"]) / p["hosszant"]
    uz = g.R * np.sin(L["menti"]) / p["hosszant"]
    gerinc = gerinces(ux, uy, uz, 6, mag + 8, alap=1.0)
    hosszant = 0.55 + 0.45 * fbm(g.X, g.Y, g.Z, 3, mag + 9)                                           # a lánc mentén változik
    T += p["Hb"] * hegy * hosszant * (0.35 + 1.4 * gerinc)
    # széthúzás: riftvölgy a kontinensen, hátság az óceánban
    T += np.where(kont_kont, k * (-1.2 * np.exp(-(d / 40) ** 2) + 0.45 * np.exp(-((d - 75) / 35) ** 2)), 0)
    T += np.where(~kont_kont, k * (1.0 * np.exp(-(d / 220) ** 2) - 0.35 * np.exp(-(d / 15) ** 2)), 0)
    # elcsúszás: keskeny törésvonal-völgy
    T -= np.where((np.abs(L["csuszas"]) > 2 * np.abs(L["ossze"])) & (np.abs(L["csuszas"]) > 1),
                  0.25 * np.exp(-(d / 10) ** 2), 0)
    return T.astype(np.float32), (p["Hb"] * hegy).astype(np.float32)


# --- kráterek és körkörös alakzatok ------------------------------------------------------------------------------

def benyom(g, T, lat0, lon0, sugar_km, fv, zaj=None):
    """Egy kör alakú alakzat ráírása a térképre: csak a körülötte lévő ablakban számol, a körbefordulást kezeli."""
    th = sugar_km / g.R
    i0 = max(0, int((0.5 - (lat0 + th) / math.pi) * g.H) - 1)
    i1 = min(g.H, int((0.5 - (lat0 - th) / math.pi) * g.H) + 2)
    maxlat = min(math.pi / 2, abs(lat0) + th)
    if maxlat >= math.pi / 2 - 1e-6 or th / max(math.cos(maxlat), 1e-6) >= math.pi:
        jj = np.arange(g.W)
    else:
        dl = th / math.cos(maxlat)
        jj = np.arange(int(((lon0 - dl) / (2 * math.pi) + 0.5) * g.W) - 1,
                       int(((lon0 + dl) / (2 * math.pi) + 0.5) * g.W) + 2) % g.W
    c = irany(math.degrees(lat0), math.degrees(lon0))
    xs, ys, zs = g.X[i0:i1][:, jj], g.Y[i0:i1][:, jj], g.Z[i0:i1][:, jj]
    ang = np.arccos(np.clip(xs * c[0] + ys * c[1] + zs * c[2], -1, 1)) * g.R
    T[i0:i1, jj] += fv(ang) if zaj is None else fv(ang, zaj[i0:i1][:, jj])


def kratermeretek(g, rng, suruseg_5km, legkisebb_km, regi_arany, legnagyobb_km=2500.0):
    """N(>D) = suruseg_5km · (D / 5 km)^-2 km²-enként, a teljes felszínre; helyük egyenletes a gömbön."""
    terulet = 4 * math.pi * g.R ** 2
    N = int(suruseg_5km * (legkisebb_km / 5.0) ** -2 * terulet)
    D = np.minimum(legkisebb_km * rng.random(N) ** -0.5, legnagyobb_km)
    lat = np.arcsin(rng.uniform(-1, 1, N))
    lon = rng.uniform(-math.pi, math.pi, N)
    regi = rng.random(N) < regi_arany
    return [dict(D=float(a), lat=float(b), lon=float(c), regi=bool(r)) for a, b, c, r in zip(D, lat, lon, regi)]


def krater_profil(rn, D, regi, mely_max_km, tores=None):
    """Komplex kráter. Mélység: a friss marsi kráterek d = 0,36 · D^0,49 km (Garvin és mtsai 2003) [fejből], a nagy
    medencéknél mely_max_km-rel korlátozva. 150 km fölött a medencét gyűrűs hegység veszi körül (mint a Hellas, az
    Argyre vagy a Hold Orientale-medencéje). tores: 0…1 zajminta, ami a peremet és a gyűrűket tömbökre töri."""
    d = min(0.36 * D ** 0.49, mely_max_km)
    h = 0.25 * d
    csucs = 0.15 * d if 15 <= D <= 150 else 0.0
    gyuru = 0.35 * d if D > 150 else 0.0
    if regi:
        d, h, csucs, gyuru = d * 0.4, h * 0.3, csucs * 0.3, gyuru * 0.5
    z = np.zeros_like(rn)
    be = rn < 1
    t = np.clip((rn[be] - 0.45) / 0.55, 0, 1)
    z[be] = -d + (d + h) * t * t * (3 - 2 * t) + csucs * np.exp(-(rn[be] / 0.12) ** 2)
    ki = (rn >= 1) & (rn < 2.5)
    z[ki] = h * rn[ki] ** -3 * np.clip((2.5 - rn[ki]) / 1.5, 0, 1) * (0.4 if regi else 1.0)
    if gyuru:
        gy = gyuru * (np.exp(-((rn - 1.45) / 0.12) ** 2) + 0.6 * np.exp(-((rn - 1.95) / 0.12) ** 2))
        z += gy * (0.15 + 1.2 * tores) if tores is not None else gy
    if tores is not None:
        z = np.where((rn > 0.85) & (rn < 1.6), z * (0.6 + 0.6 * tores), z)
    return z


# --- vízi erózió -------------------------------------------------------------------------------------------------

def _szomszedok(Hh, Ww, R):
    """A nyolc szomszéd indexe és távolsága (km) egyenközű rácson, hosszúságban körbefordulva; a sarkon túl nincs."""
    lat = (0.5 - (np.arange(Hh) + 0.5) / Hh) * math.pi
    dy = math.pi * R / Hh
    dx = 2 * math.pi * R / Ww * np.maximum(np.cos(lat), 0.02)
    ii, jj = np.meshgrid(np.arange(Hh), np.arange(Ww), indexing="ij")
    nb, dist = [], []
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di == 0 and dj == 0:
                continue
            i2 = ii + di
            ok = (i2 >= 0) & (i2 < Hh)
            k2 = np.where(ok, np.clip(i2, 0, Hh - 1) * Ww + (jj + dj) % Ww, -1)
            dd = np.sqrt((dx[:, None] * dj) ** 2 * np.ones((1, Ww)) + (dy * di) ** 2)
            nb.append(k2.ravel())
            dist.append(dd.ravel())
    terulet = (dx * dy)[:, None] * np.ones((1, Ww))
    return np.stack(nb), np.stack(dist), terulet.ravel()


def _feltoltes(z, nb, tenger, eps=1e-5):
    """Priority-flood (Barnes és mtsai 2014): minden mélyedést a kifolyási szintjéig tölt (+eps lejtéssel), a tenger
    felől indulva, így minden pontból van út lefelé a tengerig; a tó ott van, ahol a feltöltött szint a felszín felett van."""
    import heapq
    N = z.size
    zf = z.copy()
    kesz = np.zeros(N, bool)
    kezdo = np.flatnonzero(tenger) if tenger.any() else np.array([int(np.argmin(z))])
    kesz[kezdo] = True
    sor = [(float(z[k]), int(k)) for k in kezdo]
    heapq.heapify(sor)
    zl, nbl, keszl = zf.tolist(), nb.T.tolist(), kesz.tolist()
    while sor:
        h, k = heapq.heappop(sor)
        for m in nbl[k]:
            if m < 0 or keszl[m]:
                continue
            keszl[m] = True
            if zl[m] <= h + eps:
                zl[m] = h + eps
            heapq.heappush(sor, (zl[m], m))
    return np.array(zl)


def _lefolyas(z, nb, dist):
    """Legmeredekebb lejtő a nyolc szomszéd közül (D8); ahol nincs lejjebb szomszéd, a pont önmagába folyik."""
    N = z.size
    zn = np.where(nb >= 0, z[np.maximum(nb, 0)], np.inf)
    lejto = (z[None] - zn) / dist
    best = lejto.argmax(0)
    rec = np.where(lejto[best, np.arange(N)] > 0, nb[best, np.arange(N)], np.arange(N))
    return rec, dist[best, np.arange(N)]


def erozio(T, R, tengerszint, lepes=40, korszak=4, K=0.02, m=0.5, kuszas=0.03, lefele=2):
    """Vízi erózió a nedves korszakra, FastScape-szerűen (Braun és Willett 2013 implicit stream-power megoldása):
    bevágódás E = K · A^m · S (A: vízgyűjtő km², S: lejtő), a lejtők lassú kúszása (simítás), és a lehordott anyag
    lerakódása a tavakban és a tengerben (lapos aljú kráterek, hordalékos síkságok, delták), anyagmegmaradással.
    A számítás lefele-szeres ritkább rácson fut; a változást visszanagyítva adjuk az eredeti térképhez.
    Visszaad: az új térkép, és a ritka rácson a változás (bevágódás < 0, lerakódás > 0), a vízgyűjtő és a tó/tenger maszk."""
    Hh, Ww = T.shape[0] // lefele, T.shape[1] // lefele
    z0 = T.reshape(Hh, lefele, Ww, lefele).mean((1, 3)).astype(np.float64).ravel()
    z = z0.copy()
    nb, dist, ter = _szomszedok(Hh, Ww, R)
    for ep in range(korszak):
        tenger = z < tengerszint
        zf = _feltoltes(z, nb, tenger)
        zf[tenger] = z[tenger]
        rec, L = _lefolyas(zf, nb, dist)
        rec_sz, L_sz = _lefolyas(z, nb, dist)
        rec = np.where(tenger, rec_sz, rec)
        L = np.where(tenger, L_sz, L)
        to = (~tenger) & (zf > z + 1e-6)
        szint = np.where(tenger, tengerszint, zf)                  # a víz felszíne a tavakban és a tengerben
        le = np.argsort(-zf).tolist()                              # felülről lefelé
        fel = le[::-1]
        recl, Ll, terl = rec.tolist(), L.tolist(), ter.tolist()
        tol, tengl = to.tolist(), tenger.tolist()
        for _ in range(lepes // korszak):
            # vízgyűjtő
            A = terl[:]
            for k in le:
                r = recl[k]
                if r != k:
                    A[r] += A[k]
            # bevágódás, alulról felfelé (implicit, mindig stabil)
            zl = z.tolist()
            szl = szint.tolist()
            regi = zl[:]
            for k in fel:
                r = recl[k]
                if r == k or tol[k] or tengl[k]:
                    continue
                alap = max(zl[r], szl[r]) if (tol[r] or tengl[r]) else zl[r]
                F = K * A[k] ** m / Ll[k]
                uj = (zl[k] + F * alap) / (1 + F)
                if uj < zl[k]:
                    zl[k] = uj
            # lerakódás: a lehordott anyag lefelé halad, a tavakat és a tengert a víz felszínéig tölti
            Qs = [0.0] * len(zl)
            for k in le:
                q = Qs[k] + (regi[k] - zl[k]) * terl[k]
                if tol[k] or tengl[k]:
                    hely = max(0.0, (szl[k] - zl[k]) * terl[k])
                    d = min(q, hely)
                    zl[k] += d / terl[k]
                    q -= d
                r = recl[k]
                if r != k:
                    Qs[r] += q
            z = np.array(zl)
            # a lejtők kúszása: enyhe simítás a szárazon
            zz = z.reshape(Hh, Ww)
            atl = (np.roll(zz, 1, 1) + np.roll(zz, -1, 1) + np.vstack([zz[:1], zz[:-1]]) + np.vstack([zz[1:], zz[-1:]])) / 4
            z = np.where(z >= tengerszint, z + kuszas * (atl.ravel() - z), z)
        print(f"  erózió {ep + 1}/{korszak}: legnagyobb bevágódás {float((z0 - z).max()):.2f} km")
    dz = (z - z0).reshape(Hh, Ww)
    nagy = np.repeat(np.repeat(dz, lefele, 0), lefele, 1)
    # simított visszanagyítás (2×2 átlag, hogy ne legyen lépcsős)
    nagy = (nagy + np.roll(nagy, 1, 0) + np.roll(nagy, 1, 1) + np.roll(np.roll(nagy, 1, 0), 1, 1)) / 4
    Afin = np.array(A).reshape(Hh, Ww)
    return (T + nagy).astype(np.float32), dz, Afin, (to | tenger).reshape(Hh, Ww)


def terulet_kvantilis(g, T, q):
    """A területtel súlyozott q-kvantilis (pl. a tengerszint: a felszín legmélyebb q része van alatta)."""
    sor = np.argsort(T.ravel())
    w = g.w.ravel()[sor]
    cs = np.cumsum(w) / w.sum()
    return float(T.ravel()[sor][np.searchsorted(cs, q)])


# --- kimenet és előnézetek ---------------------------------------------------------------------------------------

def ment_16bit(T, ut):
    tmin, tmax = float(T.min()), float(T.max())
    Image.fromarray(((T - tmin) / (tmax - tmin) * 65535).astype(np.uint16)).save(ut)
    return tmin, tmax


def arnyekolas(g, T, azim=315.0, mag_fok=35.0, tulzas=1.0):
    dy = math.pi * g.R / g.H
    dx = 2 * math.pi * g.R / g.W * np.maximum(np.cos(g.LAT), 0.02)
    gy = (np.roll(T, 1, 0) - np.roll(T, -1, 0)) / (2 * dy) * tulzas
    gx = (np.roll(T, -1, 1) - np.roll(T, 1, 1)) / (2 * dx) * tulzas
    a, e = math.radians(azim), math.radians(mag_fok)
    return np.clip((-gx * math.cos(e) * math.sin(a) - gy * math.cos(e) * math.cos(a) + math.sin(e)) /
                   np.sqrt(1 + gx * gx + gy * gy), 0, 1), gx, gy


def elonezet(g, T, ut, tulzas=12.0):
    s, _, _ = arnyekolas(g, T, tulzas=tulzas)
    lo, hi = np.quantile(T, 0.01), np.quantile(T, 0.995)                    # a színskála a magasságok eloszlásához
    t = np.clip((T - lo) / (hi - lo), 0, 1)
    szinek = np.array([[0.16, 0.22, 0.42], [0.30, 0.45, 0.55], [0.55, 0.60, 0.45], [0.66, 0.52, 0.36],
                       [0.62, 0.42, 0.32], [0.82, 0.74, 0.66], [0.98, 0.97, 0.96]], np.float32)
    x = t * (len(szinek) - 1)
    i = np.clip(np.floor(x).astype(int), 0, len(szinek) - 2)
    fr = (x - i)[..., None]
    rgb = (szinek[i] * (1 - fr) + szinek[i + 1] * fr) * (0.35 + 0.65 * s[..., None])
    Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)).resize((2048, 1024), Image.LANCZOS).save(ut, quality=88)


def gombkep(g, T, A, ut, N=1200, nezet=(25.0, -80.0), csillag=(-0.85, 0.30, 0.43), tulzas=4.0,
            fenyszin=(1.0, 0.80, 0.60)):
    """Ortografikus gömbkép; a csillag oldalról világít. fenyszin: a csillag fényének színe sRGB-ben (4155 K kb.)."""
    _, gx, gy = arnyekolas(g, T, tulzas=tulzas)
    v = np.linspace(-1, 1, N)
    U, V = np.meshgrid(v, -v)
    r2 = U * U + V * V
    Wv = np.sqrt(np.clip(1 - r2, 0, 1))
    la0, lo0 = map(math.radians, nezet)
    ex = np.array([-math.sin(lo0), math.cos(lo0), 0.0])
    ez = np.array([math.cos(la0) * math.cos(lo0), math.cos(la0) * math.sin(lo0), math.sin(la0)])
    ey = np.cross(ez, ex)
    P = U[..., None] * ex + V[..., None] * ey + Wv[..., None] * ez
    lat = np.arcsin(np.clip(P[..., 2], -1, 1))
    lon = np.arctan2(P[..., 1], P[..., 0])
    ii = np.clip(((0.5 - lat / math.pi) * g.H).astype(int), 0, g.H - 1)
    jj = np.clip(((lon / (2 * math.pi) + 0.5) * g.W).astype(int), 0, g.W - 1)
    kel = np.stack([-np.sin(lon), np.cos(lon), np.zeros_like(lon)], -1)
    esz = np.stack([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)], -1)
    n = P - gx[ii, jj][..., None] * kel - gy[ii, jj][..., None] * esz
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    L = np.array(csillag, float)
    L /= np.linalg.norm(L)
    Lw = L[0] * ex + L[1] * ey + L[2] * ez
    rgb = ((A[ii, jj] * 2.2)[..., None] * np.clip((n * Lw).sum(-1), 0, 1)[..., None] * np.array(fenyszin)) ** (1 / 2.2)
    rgb[r2 > 1] = 0
    Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)).save(ut)


def lemezterkep(g, L, ut, Wk=2048):
    """A lemezek színezve (óceáni kék, kontinentális barna), a határok típus szerint (piros: összenyomódás,
    zöld: széthúzás, sárga: elcsúszás), nyilak: a lemezek mozgása."""
    rng = np.random.default_rng(1)
    n = len(L["adat"])
    szin = np.array([[0.25 + 0.15 * rng.random(), 0.35 + 0.15 * rng.random(), 0.60 + 0.2 * rng.random()] if not L["kont"][k]
                     else [0.55 + 0.2 * rng.random(), 0.45 + 0.15 * rng.random(), 0.30 + 0.1 * rng.random()] for k in range(n)])
    rgb = szin[L["sajat"]]
    hatar = L["tav"] < 35
    s = L["ossze"]
    rgb[hatar & (s > 1)] = [0.85, 0.15, 0.10]
    rgb[hatar & (s < -1)] = [0.20, 0.75, 0.30]
    rgb[hatar & (np.abs(s) <= 1)] = [0.95, 0.85, 0.20]
    kep = Image.fromarray((rgb * 255).astype(np.uint8)).resize((Wk, Wk // 2), Image.NEAREST)
    rajz = ImageDraw.Draw(kep)
    sk = Wk / g.W
    for la in range(-75, 76, 15):
        for lo in range(-165, 180, 15):
            i = int((0.5 - la / 180) * g.H)
            j = int((lo / 360 + 0.5) * g.W)
            k = int(L["sajat"][i, j])
            a = L["adat"][k]
            p = irany(la, lo)
            v = a["seb_cm_ev"] * np.cross(np.array(a["tengely"]), p)
            ve = v @ np.array([-math.sin(math.radians(lo)), math.cos(math.radians(lo)), 0])
            vn = v @ np.array([-math.sin(math.radians(la)) * math.cos(math.radians(lo)),
                               -math.sin(math.radians(la)) * math.sin(math.radians(lo)), math.cos(math.radians(la))])
            x0, y0 = j * sk, i * sk
            x1, y1 = x0 + ve * 4, y0 - vn * 4
            rajz.line([(x0, y0), (x1, y1)], fill=(255, 255, 255), width=2)
            rajz.ellipse([x0 - 2, y0 - 2, x0 + 2, y0 + 2], fill=(255, 255, 255))
    kep.save(ut, quality=88)
