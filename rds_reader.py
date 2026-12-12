"""Minimal reader for R serialized objects (.RDS, XDR format, version 2/3), sufficient for data frames, lists,
factors and common ALTREP vectors. Used to read the per-cell metadata deposited by the source study on Zenodo
(10.5281/zenodo.15007741) without an R installation. Usage: python rds_reader.py metadata.RDS out.csv.gz"""
import bz2
import gzip
import lzma
import struct
import sys

import numpy as np
import pandas as pd

NA_INT = -2147483648


class RObj:
    def __init__(self, rtype, value=None, attr=None):
        self.rtype, self.value, self.attr = rtype, value, attr or {}

    def __repr__(self):
        return f"RObj(type={self.rtype}, attrs={list(self.attr)})"


class Reader:
    def __init__(self, data):
        self.b, self.p, self.refs = data, 0, []

    def int(self):
        v = struct.unpack(">i", self.b[self.p:self.p + 4])[0]
        self.p += 4
        return v

    def ints(self, n):
        a = np.frombuffer(self.b, ">i4", n, self.p).astype(np.int64)
        self.p += 4 * n
        return a

    def dbls(self, n):
        a = np.frombuffer(self.b, ">f8", n, self.p).astype(float)
        self.p += 8 * n
        return a

    def length(self):
        n = self.int()
        if n == -1:
            hi, lo = self.int(), self.int()
            n = (hi << 32) + lo
        return n

    def header(self):
        fmt = self.b[:2]
        assert fmt == b"X\n", fmt
        self.p = 2
        ver = self.int(); self.int(); self.int()
        if ver == 3:
            n = self.int(); self.p += n

    def pairlist_to_dict(self, pl):
        d = {}
        while isinstance(pl, RObj) and pl.rtype == "pairlist":
            tag, car, cdr = pl.value
            d[tag] = car
            pl = cdr
        return d

    def item(self):
        flags = self.int()
        t = flags & 0xFF
        has_attr, has_tag = bool(flags & (1 << 9)), bool(flags & (1 << 10))
        if t == 254:  # NILVALUE
            return None
        if t in (242, 241, 253, 252, 251, 250):
            return RObj("env_special")
        if t == 255:  # REFSXP
            idx = flags >> 8
            if idx == 0:
                idx = self.int()
            return self.refs[idx - 1]
        if t in (247, 249, 248):  # PERSIST / PACKAGE / NAMESPACE
            self.int(); n = self.int()
            v = [self.item() for _ in range(n)]
            o = RObj("namespace", v); self.refs.append(o); return o
        if t == 4:  # ENVSXP
            o = RObj("env"); self.refs.append(o)
            self.int(); self.item(); self.item(); self.item(); self.item()
            return o
        if t == 1:  # SYMSXP
            s = self.item(); self.refs.append(s); return s
        if t in (2, 6, 3, 5, 17):  # pairlist-like
            attr = self.item() if has_attr else None
            tag = self.item() if has_tag else None
            car = self.item(); cdr = self.item()
            return RObj("pairlist", (tag, car, cdr))
        if t == 9:  # CHARSXP
            n = self.int()
            if n == -1:
                return None
            s = self.b[self.p:self.p + n].decode("utf-8", "replace"); self.p += n
            return s
        if t == 238:  # ALTREP
            info = self.item(); state = self.item(); attr = self.item()
            cls = info.value[1] if isinstance(info, RObj) else None
            name = cls if isinstance(cls, str) else str(cls)
            o = self.altrep(name, state)
            if attr is not None:
                o.attr = self.pairlist_to_dict(attr)
            return o
        if t in (10, 13):
            n = self.length(); v = self.ints(n); o = RObj("int" if t == 13 else "lgl", v)
        elif t == 14:
            n = self.length(); o = RObj("real", self.dbls(n))
        elif t == 15:
            n = self.length(); d = self.dbls(2 * n); o = RObj("cplx", d[0::2] + 1j * d[1::2])
        elif t == 16:
            n = self.length(); o = RObj("str", [self.item() for _ in range(n)])
        elif t in (19, 20):
            n = self.length(); o = RObj("list", [self.item() for _ in range(n)])
        elif t == 24:
            n = self.length(); o = RObj("raw", self.b[self.p:self.p + n]); self.p += n
        elif t == 25:
            o = RObj("S4")
        elif t in (22, 23):
            o = RObj("extptr"); self.refs.append(o); self.item(); self.item()
        else:
            raise ValueError(f"unsupported SEXP type {t} at {self.p}")
        if has_attr:
            o.attr = self.pairlist_to_dict(self.item())
        return o

    def altrep(self, name, state):
        if name == "compact_intseq":
            n, start, step = state.value[:3]
            return RObj("int", (start + step * np.arange(int(n))).astype(np.int64))
        if name == "compact_realseq":
            n, start, step = state.value[:3]
            return RObj("real", start + step * np.arange(int(n)))
        if name == "deferred_string":
            arg = state.value[1] if state.rtype == "pairlist" else state
            v = arg.value
            return RObj("str", [None if (isinstance(x, (int, np.integer)) and x == NA_INT) else str(x) for x in v])
        if name.startswith("wrap_"):
            return state.value[0]
        raise ValueError(f"unsupported ALTREP class {name}")


def to_python(o):
    if o is None:
        return None
    if not isinstance(o, RObj):
        return o
    cls = o.attr.get("class")
    cls = cls.value if isinstance(cls, RObj) else []
    if o.rtype in ("int", "lgl") and "factor" in (cls or []):
        lev = o.attr["levels"].value
        codes = o.value
        return pd.Categorical.from_codes(np.where(codes == NA_INT, -1, codes - 1), categories=lev)
    if o.rtype == "list" and "data.frame" in (cls or []):
        names = o.attr["names"].value
        cols = {nm: to_python(v) for nm, v in zip(names, o.value)}
        df = pd.DataFrame({k: (v if not isinstance(v, np.ndarray) or v.ndim == 1 else list(v)) for k, v in cols.items()})
        rn = o.attr.get("row.names")
        if isinstance(rn, RObj) and rn.rtype == "str":
            df.index = rn.value
        return df
    if o.rtype in ("int", "lgl"):
        v = o.value.astype(float)
        v[o.value == NA_INT] = np.nan
        return v
    if o.rtype in ("real", "str", "cplx"):
        return np.array(o.value, dtype=object) if o.rtype == "str" else o.value
    if o.rtype == "list":
        names = o.attr.get("names")
        vals = [to_python(v) for v in o.value]
        return dict(zip(names.value, vals)) if isinstance(names, RObj) else vals
    return o


def read_rds(path):
    raw = open(path, "rb").read()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    elif raw[:3] == b"BZh":
        raw = bz2.decompress(raw)
    elif raw[:6] == b"\xfd7zXZ\x00":
        raw = lzma.decompress(raw)
    r = Reader(raw)
    r.header()
    return r.item()


if __name__ == "__main__":
    obj = read_rds(sys.argv[1])
    print(obj)
    py = to_python(obj)
    if isinstance(py, pd.DataFrame):
        print(py.shape)
        print(py.head())
        if len(sys.argv) > 2:
            py.rename_axis("cell_id").reset_index().to_csv(sys.argv[2], index=False)
    else:
        print(type(py))
