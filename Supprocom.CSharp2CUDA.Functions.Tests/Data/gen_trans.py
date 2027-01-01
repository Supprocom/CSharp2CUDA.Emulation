"""Test data of the transcendental functions.
Usage: python3 gen_trans.py <output folder> <core-math folder> [inputs per function] [hard cases per ported function]
Writes fp128_explog.txt, fp128_trig.txt, fp128_hyp.txt. Line: name, the arguments and the correctly rounded
result, each as 32 hex digits. Seed 1, and the order of the calls
decides the inputs. The hard cases come from the .wc files of CORE-MATH 441f0ee (MIT, see THIRD-PARTY-NOTICES.txt). With ref128.py a whole run takes about an hour."""
import pathlib, random, re, sys
from fractions import Fraction as F
import ref128 as r
out, cm = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
N = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
H = int(sys.argv[4]) if len(sys.argv) > 4 else 2000
FILES = {'explog': 'exp exp2 exp10 expm1 log log2 log10 log1p pow', 'trig': 'sin cos tan asin acos atan',
         'hyp': 'sinh cosh tanh asinh acosh atanh hypot'}
PORT = 'acos asin atan cos exp exp10 exp2 expm1 hypot log sin tan'.split()
TWO_ARGS = ('pow', 'hypot')
rng = random.Random(1)
def in_domain(name, x):
    if r.isnan(x): return True
    v = r.val_ext(x)
    if name in ('log', 'log2', 'log10'): return v > 0
    if name == 'log1p': return v > -1
    if name in ('asin', 'acos', 'atanh'): return abs(v) <= 1
    if name == 'acosh': return v >= 1
    return True
def scaled(lo, hi): return (rng.getrandbits(1) << 127) | ((16383 + rng.randint(lo, hi)) << 112) | rng.getrandbits(112)
def special():
    half_pi = r.F(r.pi(r.W), 1 << (r.W + 1))
    p = rng.choice([F(0), F(1), F(-1), F(1135652, 100), F(-1143346, 100), F(-11356), half_pi * rng.randint(1, 8), -half_pi * rng.randint(1, 8)])
    b = r.rnd(p); d = rng.randint(-100, 100)
    if r.iszero(b): return (rng.getrandbits(1) << 127) | abs(d)
    return (b & r.SIGN) | max(0, (b & ~r.SIGN) + d)
def small():
    if rng.getrandbits(1): return (rng.getrandbits(1) << 127) | rng.getrandbits(rng.randint(1, 112))
    return scaled(-16382, -101)
KINDS = [(400, lambda: scaled(-10, 10)), (200, lambda: rng.getrandbits(128)), (200, special), (200, small)]
def one(name, make):
    for _ in range(2000):
        x = make()
        if in_domain(name, x): return x
    # a kind that never lands in the domain (small values for acosh): 1 plus a few units
    return r.ONE_ + rng.randint(0, 1000)
def fraction(t):
    s = -1 if t.startswith('-') else 1
    t = t.lstrip('+-').rstrip('qQ,')
    if t.lower().startswith('0x'):
        m = re.fullmatch(r'0[xX]([0-9a-fA-F]*)\.?([0-9a-fA-F]*)(?:[pP]([+-]?\d+))?', t)
        whole, frac, e = m.group(1), m.group(2), int(m.group(3) or 0)
        return s * F(int((whole + frac) or '0', 16)) * F(2) ** (e - 4 * len(frac))
    return s * F(t)
def hard(name):
    path = cm / 'src' / 'binary128' / name / (name + 'q.wc')
    lines = [l.split('#')[0].strip() for l in path.read_text().splitlines()]
    lines = [l for l in lines if l and not re.search('nan|inf', l, re.I)]
    k = max(1, len(lines) // H)
    for l in lines[::k][:H]:
        t = [v for v in re.split(r'[\s,]+', l) if v]
        yield [r.rnd(fraction(v), neg_zero=v.startswith('-')) for v in t[:2 if name in TWO_ARGS else 1]]
def line(name, a): return ' '.join([name] + [r.h(v) for v in a + [r.call(name, *a)]]) + '\n'
for file, names in FILES.items():
    with open(out / f'fp128_{file}.txt', 'w') as f:
        for name in names.split():
            n = 2 if name in TWO_ARGS else 1
            for count, make in KINDS:
                for _ in range(count * N // 1000):
                    f.write(line(name, [one(name, make) for _ in range(n)]))
            if name in PORT and H:
                for a in hard(name): f.write(line(name, a))
            print(name, flush=True)
