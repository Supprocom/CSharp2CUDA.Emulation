"""Test data of the exact operations. Usage: python3 gen_exact.py <output file> [lines per operation] [fmod pairs]
Line: name, the arguments and the result, each as 32 hex digits. Seed 1. Never imports make_items.py."""
import random, sys
import ref128 as r
out = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
M = int(sys.argv[3]) if len(sys.argv) > 3 else 500
rng = random.Random(1)
def bits_(): return rng.getrandbits(128)
def near(e): return (rng.getrandbits(1) << 127) | (max(0, min(32766, e + rng.randint(-3, 3))) << 112) | rng.getrandbits(112)
def denormal(): return (rng.getrandbits(1) << 127) | rng.getrandbits(rng.randint(1, 112))
ARGS = {'add': 2, 'sub': 2, 'mul': 2, 'div': 2, 'sqrt': 1, 'fma': 3}
def draw(kind, n):
    if kind == 0: return [bits_() for _ in range(n)]
    if kind == 1:
        e = rng.randint(3, 32763); return [near(e) for _ in range(n)]
    if kind == 2: return [denormal() for _ in range(n)]
    x, y = near(16383), near(16383)
    return [x, y, r.mul_(x, y) ^ r.SIGN]
with open(out, 'w') as f:
    for name, n in ARGS.items():
        kinds = 4 if name == 'fma' else 3
        for i in range(N):
            a = draw(i % kinds, n)
            f.write(' '.join([name] + [r.h(v) for v in a + [r.call(name, *a)]]) + '\n')
    for name in ('fmod', 'remainder'):
        for i in range(M):
            a = draw(i % 3, 2)
            f.write(' '.join([name] + [r.h(v) for v in a + [r.call(name, *a)]]) + '\n')
