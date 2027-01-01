"""Własny kod QC-LDPC: n = 1536 = 24 x 64, sprawności 1/2, 2/3, 3/4, 5/6.

Z = 64 (potęga dwójki), żeby przesunięcia cykliczne były tanie na Cortex-M.
Macierze powstają z ustalonego ziarna i są zawsze takie same; `export_c()` daje
tablice do przyszłej wersji w C. Zmiana ziarna lub stopni = zmiana protokołu!
"""
import functools
import random
import numpy as np

Z = 64
NB = 24
N = Z * NB

# stopnie kolumn informacyjnych
_DEG = {
    "1/2": (12, [11, 10] + [5] * 2 + [4] * 2 + [3] * 6),
    "2/3": (8, [8, 8, 7] + [4] * 7 + [3] * 6),
    "3/4": (6, [6] * 4 + [4] * 6 + [3] * 8),
    "5/6": (4, [4] * 10 + [3] * 10),
}


def _build(mb, degs, seed):
    """Zachłannie: bez cykli długości 4, możliwie mało cykli długości 6."""
    rng = random.Random(seed)
    kb = NB - mb
    H = -np.ones((mb, NB), int)
    diffs = {(a, b): [] for a in range(mb) for b in range(mb) if a != b}

    def add(col, sh):
        for r, s in sh.items():
            H[r, col] = s
        for a in sh:
            for b in sh:
                if a != b:
                    diffs[a, b].append((sh[a] - sh[b]) % Z)

    def cost(sh):
        rows = list(sh)
        c6 = 0
        for i, a in enumerate(rows):
            for b in rows[:i]:
                d = (sh[a] - sh[b]) % Z
                if d in diffs[a, b]:
                    return None
                for r in range(mb):
                    if r != a and r != b:
                        other = set(diffs[r, b])
                        c6 += sum((d - x) % Z in other for x in diffs[a, r])
        return c6

    # parzystość: kolumna wagi 3 (1, 0, 1) i podwójna przekątna
    add(kb, {0: 1, mb // 2: 0, mb - 1: 1})
    for j in range(1, mb):
        add(kb + j, {j - 1: 0, j: 0})
    for c, deg in enumerate(degs):
        best = None
        for _ in range(300):
            load = (H[:, :] >= 0).sum(1) + np.array([rng.random() for _ in range(mb)])
            rows = sorted(int(r) for r in np.argsort(load)[:deg])
            sh = {r: rng.randrange(Z) for r in rows}
            k = cost(sh)
            if k is not None and (best is None or k < best[0]):
                best = (k, sh)
        if best is None:
            raise RuntimeError("nie znaleziono kolumny bez cykli 4")
        add(c, best[1])
    return H


class Code:
    def __init__(self, rate):
        self.mb, degs = _DEG[rate]
        self.rate = rate
        self.kb = NB - self.mb
        self.k = self.kb * Z
        self.H = _build(self.mb, degs, seed=2027)
        self.layers = []
        i = np.arange(Z)
        for r in range(self.mb):
            cols = np.flatnonzero(self.H[r] >= 0)
            self.layers.append(np.stack([c * Z + (i + self.H[r, c]) % Z for c in cols]))

    def encode(self, bits):
        """bits: (k,) -> (n,) słowo systematyczne."""
        u = np.asarray(bits, np.uint8).reshape(self.kb, Z)
        lam = np.zeros((self.mb, Z), np.uint8)
        for r in range(self.mb):
            for c in range(self.kb):
                if self.H[r, c] >= 0:
                    lam[r] ^= np.roll(u[c], -self.H[r, c])
        p = np.zeros((self.mb, Z), np.uint8)
        p[0] = np.bitwise_xor.reduce(lam)
        acc = lam[0] ^ np.roll(p[0], -1)
        for j in range(1, self.mb):
            p[j] = acc
            acc = acc ^ lam[j]
            if j == self.mb // 2:
                acc = acc ^ p[0]
        return np.concatenate([u.ravel(), p.ravel()])

    def check(self, cw):
        return not any(np.bitwise_xor.reduce(cw[ix]).any() for ix in self.layers)

    def decode(self, llr, iters=25, alpha=0.8):
        """Warstwowy znormalizowany min-sum. llr > 0 oznacza bit 0. -> (bity, ok, iteracje)"""
        L = np.clip(np.asarray(llr, np.float32), -30, 30).copy()
        R = [np.zeros(ix.shape, np.float32) for ix in self.layers]
        col = np.arange(Z)
        for it in range(1, iters + 1):
            for l, ix in enumerate(self.layers):
                q = L[ix] - R[l]
                mag = np.abs(q)
                m1i = mag.argmin(0)
                m1 = mag[m1i, col]
                mag[m1i, col] = np.inf
                m2 = mag.min(0)
                neg = q < 0
                sgn = np.where(neg ^ (neg.sum(0) & 1).astype(bool), -1.0, 1.0)
                out = np.broadcast_to(m1, q.shape).copy()
                out[m1i, col] = m2
                R[l] = (alpha * sgn * out).astype(np.float32)
                L[ix] = q + R[l]
            hard = (L < 0).astype(np.uint8)
            if self.check(hard):
                return hard[: self.k], True, it
        return hard[: self.k], False, iters


@functools.lru_cache(None)
def get(rate):
    return Code(rate)


def export_c():
    """Tablice przesunięć jako nagłówek C (-1 = blok zerowy)."""
    out = ["#pragma once", "#include <stdint.h>", f"#define LDPC_Z {Z}", f"#define LDPC_NB {NB}"]
    for rate in _DEG:
        H = get(rate).H
        out.append(f"static const int8_t ldpc_{rate.replace('/', '_')}[{len(H)}][{NB}] = {{")
        out += ["  {" + ",".join(f"{v:3d}" for v in row) + "}," for row in H]
        out.append("};")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    print(export_c(), end="")
