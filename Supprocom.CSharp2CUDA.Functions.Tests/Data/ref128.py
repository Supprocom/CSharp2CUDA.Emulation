"""Reference values for binary128, from Python integers and fractions only. Not the package's code.
A finite value is a Fraction; zeros, infinities and NaN are handled by the callers."""
from fractions import Fraction as F
from math import isqrt
P, EMIN, BIAS = 113, -16382, 16383
SIGN = 1 << 127
INF = 0x7fff << 112
NAN = INF | (1 << 111)
MAX = INF - 1
TRUE_MIN = 1

def dec(b):
    s = b >> 127; e = (b >> 112) & 0x7fff; f = b & ((1 << 112) - 1)
    if e == 0x7fff: return ('nan' if f else 'inf', s)
    m = f if e == 0 else f | (1 << 112)
    q = (1 if e == 0 else e) - BIAS - 112
    v = F(m) * F(2) ** q
    return ('fin', s, -v if s else v)

def val(b): return dec(b)[2]

def ilog2(v):
    n, d = v.numerator, v.denominator
    e = n.bit_length() - d.bit_length()
    if F(2) ** e > v: e -= 1
    return e

def rnd(v, neg_zero=False, p=P, emin=EMIN, emax=16383, fbits=112, ebits=15):
    """Bits of the fraction v rounded once, ties to even, in the given format."""
    top = 1 << (fbits + ebits)
    if v == 0: return top if neg_zero else 0
    s = top if v < 0 else 0
    v = abs(v)
    q = max(ilog2(v), emin) - (p - 1)
    n, d = v.numerator, v.denominator
    if q >= 0: d <<= q
    else: n <<= -q
    k, r = divmod(n, d)
    if 2 * r > d or (2 * r == d and k & 1): k += 1
    bits = ((q + p - 1 - emin) << fbits) + k
    inf = ((1 << ebits) - 1) << fbits
    return s | min(bits, inf)

def to_double_bits(v): return rnd(v, p=53, emin=-1022, fbits=52, ebits=11)
def dbl_val(b64):
    import struct
    return F(struct.unpack('>d', b64.to_bytes(8, 'big'))[0])
def via_double(v): return rnd(dbl_val(to_double_bits(v)))
def x87(v):                              # rounded to the 64-bit significand of x87
    s = F(2) ** (ilog2(abs(v)) - 63); return round(v / s) * s
def q(x): return rnd(F(x))
def h(b): return '%032x' % b

def sqrt_bits(v):
    if v == 0: return 0
    n, d = v.numerator, v.denominator
    k = 300 - ilog2(v) // 2
    N = n << (2 * k) if k >= 0 else n >> (-2 * k)
    s, r = divmod(N, d)
    root = isqrt(s)
    exact = r == 0 and root * root == s
    return rnd((F(2 * root + (0 if exact else 1), 2)) / F(2) ** k)

# ---- elementary functions, fixed point with W fraction bits ----
W = 700

def atan_inv(x, w):
    t = (1 << w) // x; s = t; n = 1; x2 = x * x; sg = 1
    while t:
        t //= x2; n += 2; sg = -sg; s += sg * (t // n)
    return s

_PW = 20000
_pi = []
def pi(w):
    if not _pi:
        g = _PW + 32
        _pi.append((16 * atan_inv(5, g) - 4 * atan_inv(239, g)) >> 32)
    return _pi[0] >> (_PW - w)

def fx(v, w=W): return (v.numerator << w) // v.denominator
def unfx(a, w=W): return F(a, 1 << w)

def atanh_series(z):            # z fixed
    z2 = (z * z) >> W; t = z; s = z; n = 1
    while t not in (0, -1):
        t = (t * z2) >> W; n += 2; s += t // n
    return s

LN2 = 2 * atanh_series((1 << W) // 3)

def ln(v):
    """natural logarithm of a positive fraction, as a fraction"""
    e = ilog2(v); m = v / F(2) ** e
    if m > F(3, 2): m /= 2; e += 1
    z = (m - 1) / (m + 1)
    if z == 0: return unfx(e * LN2)
    k = max(0, -ilog2(abs(z)))           # keep relative precision for tiny z
    zz = fx(z, W + k); z2 = (zz * zz) >> (W + k); t = zz; s = zz; n = 1
    while t not in (0, -1):
        t = (t * z2) >> (W + k); n += 2; s += t // n
    return 2 * unfx(s, W + k) + unfx(e * LN2)

def tiny(x): return abs(x) < F(1, 2 ** 400)

def expm1_small(x):              # x a fraction, |x| < 1; relative precision kept
    if x == 0: return F(0)
    if tiny(x): return x + x * x / 2
    k = max(0, -ilog2(abs(x)))
    w = W + k; a = fx(x, w); t = a; s = a; n = 1
    while t not in (0, -1):
        n += 1; t = ((t * a) >> w) // n; s += t
    return unfx(s, w)

def exp(x):
    if x > 12000: return F(2) ** 20000      # past every overflow limit
    if x < -12000: return F(1, 2 ** 20000)
    ln2 = unfx(LN2)
    n = round(x / ln2)
    return (1 + expm1_small(x - n * ln2)) * F(2) ** n

def sincos(x):
    """x a fraction, any size; returns (sin, cos)"""
    mag = max(0, ilog2(abs(x))) if x else 0
    w = W + mag + 200
    half_pi = F(pi(w), 1 << (w + 1))
    n = round(x / half_pi); r = x - n * half_pi
    k = max(0, -ilog2(abs(r))) if r else 0
    ww = W + k
    a = fx(r, ww); a2 = (a * a) >> ww
    s = a; t = a; i = 1
    while t not in (0, -1):
        t = -(((t * a2) >> ww) // ((i + 1) * (i + 2))); i += 2; s += t
    c = 1 << ww; t = 1 << ww; i = 0
    while t not in (0, -1):
        t = -(((t * a2) >> ww) // ((i + 1) * (i + 2))); i += 2; c += t
    s, c = unfx(s, ww), unfx(c, ww)
    return [(s, c), (c, -s), (-s, -c), (-c, s)][n % 4]

def atan(x):
    if x == 0: return F(0)
    if tiny(x): return x - x ** 3 / 3
    if abs(x) > 1:
        h_ = F(pi(W), 1 << (W + 1))
        return (h_ if x > 0 else -h_) - atan(1 / x)
    halv = 0
    while abs(x) > F(1, 16):
        r = unfx(isqrt(fx(1 + x * x, 2 * W)), W)
        x = x / (1 + r); halv += 1
        x = unfx(fx(x))
    k = max(0, -ilog2(abs(x))) if x else 0
    w = W + k; a = fx(x, w); a2 = (a * a) >> w; t = a; s = a; n = 1; sg = 1
    while t not in (0, -1):
        t = (t * a2) >> w; n += 2; sg = -sg; s += sg * (t // n)
    return unfx(s, w) * 2 ** halv

def sqrtf(v):
    k = W + max(0, -ilog2(v))
    return F(isqrt(fx(v, 2 * k)), 1 << k)
def asin(x):
    if abs(x) == 1: return x * F(pi(W), 1 << (W + 1))
    return atan(x / sqrtf(1 - x * x))
def acos(x): return F(pi(W), 1 << (W + 1)) - asin(x)
def expm1(x): return expm1_small(x) if abs(x) < F(1, 2) else exp(x) - 1
def sinh(x):
    e = expm1(x); return (e + e / (1 + e)) / 2
def cosh(x): return (exp(x) + exp(-x)) / 2
def tanh(x):
    e = expm1(2 * x); return e / (e + 2)
def asinh(x):
    a = abs(x); r = ln1p(a + a * a / (1 + sqrtf(1 + a * a))); return r if x >= 0 else -r
def acosh(x): return ln1p((x - 1) + sqrtf((x - 1) * (x + 1))) if x > 1 else F(0)
def ln1p(x): return ln(1 + x)
def atanh(x): return ln1p(2 * x / (1 - x)) / 2

# ---- every function of the items, on 128-bit patterns, special values included ----
NINF, ONE_ = INF | SIGN, BIAS << 112
def isnan(b): return (b & ~SIGN) > INF
def isinf(b): return (b & ~SIGN) == INF
def iszero(b): return (b & ~SIGN) == 0
def neg(b): return b >> 127
def fin(b): return (b & ~SIGN) < INF
def signed(s, mag): return (SIGN if s else 0) | mag
def isint(v): return v.denominator == 1
def odd(v): return isint(v) and v.numerator & 1 == 1

def add_(x, y):
    if isnan(x) or isnan(y): return NAN
    if isinf(x): return NAN if isinf(y) and x != y else x
    if isinf(y): return y
    v = val(x) + val(y)
    return rnd(v, neg_zero=iszero(x) and iszero(y) and neg(x) and neg(y))
def sub_(x, y): return add_(x, y ^ SIGN)
def mul_(x, y):
    s = neg(x) ^ neg(y)
    if isnan(x) or isnan(y): return NAN
    if isinf(x) or isinf(y): return NAN if iszero(x) or iszero(y) else signed(s, INF)
    return signed(s, rnd(abs(val(x) * val(y))))
def div_(x, y):
    s = neg(x) ^ neg(y)
    if isnan(x) or isnan(y) or (isinf(x) and isinf(y)) or (iszero(x) and iszero(y)): return NAN
    if isinf(x) or iszero(y): return signed(s, INF)
    if isinf(y) or iszero(x): return signed(s, 0)
    return signed(s, rnd(abs(val(x) / val(y))))
def fma_(x, y, z):
    s = neg(x) ^ neg(y)
    if isnan(x) or isnan(y) or isnan(z): return NAN
    if isinf(x) or isinf(y):
        if iszero(x) or iszero(y) or (isinf(z) and neg(z) != s): return NAN
        return signed(s, INF)
    if isinf(z): return z
    pr = val(x) * val(y); v = pr + val(z)
    return rnd(v, neg_zero=pr == 0 and iszero(z) and s and neg(z))
def sqrt_(x):
    if isnan(x): return NAN
    if iszero(x): return x
    if neg(x): return NAN
    return x if isinf(x) else sqrt_bits(val(x))

def fmod_(x, y, near=False):
    if isnan(x) or isnan(y) or isinf(x) or iszero(y): return NAN
    if isinf(y) or iszero(x): return x
    a, b = val(x), val(y); t = a / b
    n = round(t) if near else int(t)
    return rnd(a - n * b, neg_zero=neg(x))
def remainder_(x, y): return fmod_(x, y, True)
def fabs_(x): return x & ~SIGN
def copysign_(x, y): return (x & ~SIGN) | (y & SIGN)
def fmax_(x, y, low=False):
    if isnan(x): return NAN if isnan(y) else y
    if isnan(y): return x
    if iszero(x) and iszero(y): return (x | y) if low else (x & y)
    return x if (val_ext(x) < val_ext(y)) == low else y
def fmin_(x, y): return fmax_(x, y, True)
def val_ext(b): return F(-1 if neg(b) else 1) * F(2) ** 20000 if isinf(b) else val(b)
def fdim_(x, y):
    if isnan(x) or isnan(y): return NAN
    return sub_(x, y) if val_ext(x) > val_ext(y) else 0
def _whole(x, pick):
    if isnan(x): return NAN
    if not fin(x): return x
    return rnd(F(pick(val(x))), neg_zero=neg(x))
def ceil_(x): return _whole(x, lambda v: -((-v.numerator) // v.denominator))
def floor_(x): return _whole(x, lambda v: v.numerator // v.denominator)
def trunc_(x): return _whole(x, int)
def rint_(x): return _whole(x, round)
def round_(x): return _whole(x, lambda v: (1 if v >= 0 else -1) * int(abs(v) + F(1, 2)))
def frexp_(x):
    """(fraction bits, nptr)"""
    if isnan(x) or isinf(x) or iszero(x): return (x, 0)
    v = val(x); e = ilog2(abs(v)) + 1
    return (rnd(v / F(2) ** e), e)
def ldexp_(x, n):
    if isnan(x) or isinf(x) or iszero(x): return x
    n = max(-40000, min(40000, n))
    return rnd(val(x) * F(2) ** n, neg_zero=neg(x))
def modf_(x):
    """(fraction bits, iptr bits)"""
    if isnan(x): return (NAN, NAN)
    if isinf(x): return (x & SIGN, x)
    i = trunc_(x)
    return (rnd(val(x) - val(i), neg_zero=neg(x)), i)
def ilogb_(x):
    if isnan(x) or iszero(x): return -2147483648
    if isinf(x): return 2147483647
    return ilog2(abs(val(x)))
def isnan_(x): return int(isnan(x))
def isunordered_(x, y): return int(isnan(x) or isnan(y))

def _pow2(n): return F(2) ** max(-20000, min(20000, n))
def _exp(x, base):
    if isnan(x): return NAN
    if isinf(x): return 0 if neg(x) else INF
    v = val(x)
    if abs(v) > 20000: return 0 if v < 0 else INF
    if base == 2: return rnd(_pow2(int(v)) if isint(v) else exp(v * unfx(LN2)))
    if base == 10:
        if isint(v) and abs(v) <= 6000: return rnd(F(10) ** int(v))
        return rnd(exp(v * ln(F(10))))
    return rnd(exp(v))
def exp_(x): return _exp(x, 0)
def exp2_(x): return _exp(x, 2)
def exp10_(x): return _exp(x, 10)
def expm1_(x):
    if isnan(x): return NAN
    if iszero(x): return x
    if isinf(x): return rnd(F(-1)) if neg(x) else INF
    v = val(x)
    if v > 20000: return INF
    if v < -20000: return rnd(F(-1))
    return rnd(expm1(v))
def _log(x, base):
    if isnan(x): return NAN
    if iszero(x): return NINF
    if neg(x): return NAN
    if isinf(x): return INF
    r_ = ln(val(x))
    if base: r_ /= ln(F(base))
    return rnd(r_)
def log_(x): return _log(x, 0)
def log2_(x): return _log(x, 2)
def log10_(x): return _log(x, 10)
def log1p_(x):
    if isnan(x): return NAN
    if iszero(x): return x
    if isinf(x): return NAN if neg(x) else INF
    v = val(x)
    if v == -1: return NINF
    return NAN if v < -1 else rnd(ln1p(v))
def pow_(x, y):
    if iszero(y) or x == ONE_: return ONE_
    if isnan(x) or isnan(y): return NAN
    yint = fin(y) and isint(val(y)); yodd = fin(y) and odd(val(y))
    s = neg(x) and yodd
    if isinf(y):
        m = F(2) ** 20000 if isinf(x) else abs(val(x))
        if m == 1: return ONE_
        return INF if (m > 1) != bool(neg(y)) else 0
    if isinf(x): return signed(s, 0 if neg(y) else INF)
    if iszero(x): return signed(s, INF if neg(y) else 0)
    a, b = val(x), val(y)
    if a < 0 and not yint: return NAN
    m = abs(a)
    if m == 1: return signed(s, ONE_)
    lg = b * ln(m)
    if lg > 20000: return signed(s, INF)
    if lg < -20000: return signed(s, 0)
    if yint and abs(b) <= 256: res = m ** int(b)          # exact, so ties are decided exactly
    elif m == 4 and b == F(1, 2): res = F(2)
    else: res = exp(lg)
    return signed(s, rnd(res))
def hypot_(x, y):
    if isinf(x) or isinf(y): return INF
    if isnan(x) or isnan(y): return NAN
    return sqrt_bits(val(x) ** 2 + val(y) ** 2)
def sin_(x):
    if isnan(x) or isinf(x): return NAN
    return x if iszero(x) else rnd(_sin(val(x)))
def _sin(v): return v - v ** 3 / 6 if tiny(v) else sincos(v)[0]
def cos_(x):
    if isnan(x) or isinf(x): return NAN
    v = val(x)
    return ONE_ if tiny(v) else rnd(sincos(v)[1])
def tan_(x):
    if isnan(x) or isinf(x): return NAN
    if iszero(x): return x
    v = val(x)
    if tiny(v): return rnd(v + v ** 3 / 3)
    a, b = sincos(v); return rnd(a / b)
def _halfpi(): return F(pi(W), 1 << (W + 1))
def asin_(x):
    if isnan(x) or isinf(x) or abs(val(x)) > 1: return NAN
    return x if iszero(x) else rnd(val(x) + val(x) ** 3 / 6 if tiny(val(x)) else asin(val(x)))
def acos_(x):
    if isnan(x) or isinf(x) or abs(val(x)) > 1: return NAN
    v = val(x)
    if v == 1: return 0
    return rnd(_halfpi() - v if tiny(v) else acos(v))
def atan_(x):
    if isnan(x): return NAN
    if iszero(x): return x
    if isinf(x): return signed(neg(x), rnd(_halfpi()))
    return rnd(atan(val(x)))
def sinh_(x):
    if isnan(x): return NAN
    if iszero(x) or isinf(x): return x
    v = val(x)
    if abs(v) > 20000: return signed(neg(x), INF)
    return rnd(v + v ** 3 / 6 if tiny(v) else sinh(v))
def cosh_(x):
    if isnan(x): return NAN
    if isinf(x): return INF
    v = val(x)
    if abs(v) > 20000: return INF
    return ONE_ if tiny(v) else rnd(cosh(v))
def tanh_(x):
    if isnan(x): return NAN
    if iszero(x): return x
    if isinf(x) or abs(val(x)) > 200: return signed(neg(x), ONE_)
    v = val(x); return rnd(v - v ** 3 / 3 if tiny(v) else tanh(v))
def asinh_(x):
    if isnan(x): return NAN
    if iszero(x) or isinf(x): return x
    v = val(x); return rnd(v - v ** 3 / 6 if tiny(v) else asinh(v))
def acosh_(x):
    if isnan(x): return NAN
    if isinf(x): return NAN if neg(x) else INF
    v = val(x)
    if v < 1: return NAN
    return 0 if v == 1 else rnd(acosh(v))
def atanh_(x):
    if isnan(x): return NAN
    if isinf(x) or abs(val(x)) > 1: return NAN
    if iszero(x): return x
    v = val(x)
    if abs(v) == 1: return signed(neg(x), INF)
    return rnd(v + v ** 3 / 3 if tiny(v) else atanh(v))

def call(name, *args): return globals()[name + '_'](*args)
