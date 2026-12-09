"""Generates layers_060_golden.json: expected values for the layers, pooling
operators and losses that arrived with the 0.6.0 work.

The expected values do NOT come from BrowserGNN. They come from the float64
NumPy functions below, written from the papers and from PyTorch Geometric's
documented semantics:

  ChebConv   PyG ChebConv: self-loops are removed, L = I - D^-1/2 A D^-1/2
             ('sym') or I - D^-1 A ('rw'), L~ = (2 / lambda_max) L - I,
             Chebyshev recurrence, messages flow source -> target.
  EdgeConv   x_i' = aggr_j MLP([x_i || x_j - x_i]), MLP = Linear, ReLU, Linear.
             A node with no incoming edge gets 0.
  TAGConv    sum_k A_hat^k X W_k + b. BrowserGNN's TAGConv adds the missing
             self-loops before normalizing (PyG's does not); the reference
             follows BrowserGNN's documented choice.
  GraphConv  R-GCN: root x_i + sum_r aggr_{j in N_r(i)} W_r x_j + b.
  TopKPool   score = act(X p / ||p||); keep the ceil(ratio N) best; gate the
             kept features by their score; keep edges between kept nodes.
             Kept nodes stay in their original order (PyG orders by score).
  GlobalPool mean, max, sum and softmax-attention readout, per graph.
  Losses     contrastive, triplet margin and InfoNCE; gradients by central
             differences of the float64 loss (h = 1e-6).

Inputs are fixed here; parameters are float32 values so that the library
holds exactly the same numbers.

Usage: python3 make_layers_060_golden.py forward_golden.json > layers_060_golden.json
"""
import json, sys, math
import numpy as np

base = json.load(open(sys.argv[1]))
N, F = base['N'], base['F']
X = np.array(base['x'], dtype=np.float64).reshape(N, F)
GRAPHS = dict(base['graphs'])
# An undirected graph (both directions listed): a 6-ring with one chord.
und = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (1, 4)]
GRAPHS['sym'] = [[a for a, b in und] + [b for a, b in und], [b for a, b in und] + [a for a, b in und]]

rng = np.random.default_rng(20261208)


def param(*shape):
    """Fixed parameter: values of order 1 that are exactly representable in float32."""
    return rng.uniform(-1, 1, size=shape).astype(np.float32).astype(np.float64)


def pack(a):
    a = np.asarray(a, dtype=np.float64)
    return {'shape': list(a.shape), 'data': a.ravel().tolist()}


def edges(name):
    s, t = GRAPHS[name]
    return np.array(s), np.array(t)


# ---------------------------------------------------------------- ChebConv
def cheb(s, t, x, Ws, b, lam, norm):
    keep = s != t
    s, t = s[keep], t[keep]
    deg = np.bincount(s, minlength=N).astype(float)

    def lap(v):  # scaled Laplacian applied to v
        out = np.zeros_like(v)
        for a, c in zip(s, t):
            if norm == 'sym':
                w = 1.0 / math.sqrt(deg[a] * deg[c]) if deg[a] > 0 and deg[c] > 0 else 0.0
            else:
                w = 1.0 / deg[a]
            out[c] += -w * v[a]
        return (2.0 / lam) * (v + out) - v

    T0, out = x, x @ Ws[0]
    if len(Ws) > 1:
        T1 = lap(x)
        out = out + T1 @ Ws[1]
        for k in range(2, len(Ws)):
            T2 = 2 * lap(T1) - T0
            out = out + T2 @ Ws[k]
            T0, T1 = T1, T2
    return out + b


# ---------------------------------------------------------------- EdgeConv
def edgeconv(s, t, x, W1, b1, W2, b2, aggr):
    out = np.zeros((N, W2.shape[1]))
    for i in range(N):
        js = s[t == i]
        if len(js) == 0:
            continue
        e = np.concatenate([np.repeat(x[i][None], len(js), 0), x[js] - x[i]], axis=1)
        m = np.maximum(0, e @ W1 + b1) @ W2 + b2
        out[i] = {'max': m.max(0), 'mean': m.mean(0), 'sum': m.sum(0)}[aggr]
    return out


# ---------------------------------------------------------------- TAGConv
def tag(s, t, x, Ws, b, normalize):
    has_loop = set(int(a) for a, c in zip(s, t) if a == c)
    missing = [i for i in range(N) if i not in has_loop]
    s = np.concatenate([s, missing]).astype(int)
    t = np.concatenate([t, missing]).astype(int)
    deg = np.bincount(t, minlength=N).astype(float)
    A = np.zeros((N, N))
    for a, c in zip(s, t):
        A[c, a] += 1.0 / math.sqrt(deg[a] * deg[c]) if normalize else 1.0
    h, out = x, x @ Ws[0]
    for k in range(1, len(Ws)):
        h = A @ h
        out = out + h @ Ws[k]
    return out + b


# ---------------------------------------------------------------- GraphConv (R-GCN)
def rgcn(s, t, types, x, W, root, b, aggr):
    out = x @ root
    for r in range(W.shape[0]):
        h = x @ W[r]
        for i in range(N):
            js = s[(t == i) & (types == r)]
            if len(js) == 0:
                continue
            v = h[js]
            out[i] += {'mean': v.mean(0), 'sum': v.sum(0), 'max': v.max(0)}[aggr]
    return out + b


# ---------------------------------------------------------------- TopKPool
def topk(s, t, x, p, ratio, act):
    raw = (x @ p) / np.linalg.norm(p)
    score = {'tanh': np.tanh(raw), 'sigmoid': 1 / (1 + np.exp(-raw))}[act]
    k = max(1, math.ceil(N * ratio))
    order = sorted(range(N), key=lambda i: (-score[i], i))[:k]
    perm = sorted(order)
    new = {old: i for i, old in enumerate(perm)}
    ei = [(new[a], new[c]) for a, c in zip(s.tolist(), t.tolist()) if a in new and c in new]
    return {
        'scores': score.tolist(),
        'perm': perm,
        'x': pack(x[perm] * score[perm][:, None]),
        'src': [a for a, _ in ei],
        'dst': [c for _, c in ei],
    }


# ---------------------------------------------------------------- GlobalPool
def readout(x, batch, kind, gate=None):
    rows = []
    for g in range(int(batch.max()) + 1):
        v = x[batch == g]
        if kind == 'attention':
            a = gate[batch == g]
            w = np.exp(a - a.max())
            w /= w.sum()
            rows.append((w[:, None] * v).sum(0))
        else:
            rows.append({'mean': v.mean(0), 'max': v.max(0), 'sum': v.sum(0)}[kind])
    return np.array(rows)


# ---------------------------------------------------------------- losses
def contrastive(a, o, y, margin):
    d = np.linalg.norm(a - o, axis=1)
    return np.where(y == 0, 0.5 * d ** 2, 0.5 * np.maximum(margin - d, 0) ** 2)


def triplet(a, p, n, margin, pnorm):
    dist = (lambda u: np.abs(u).sum(1)) if pnorm == 1 else (lambda u: np.linalg.norm(u, axis=1))
    return np.maximum(dist(a - p) - dist(a - n) + margin, 0)


def infonce(a, p, n, temp):
    unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
    a, p, n = unit(a), unit(p), unit(n)
    out = []
    for i in range(a.shape[0]):
        negs = n if n.ndim == 2 else n[i]
        logits = np.concatenate([[a[i] @ p[i]], negs @ a[i]]) / temp
        m = logits.max()
        out.append(-logits[0] + m + math.log(np.exp(logits - m).sum()))
    return np.array(out)


def numgrad(f, args, which, h=1e-6):
    """Central-difference gradient of scalar f with respect to args[which]."""
    g = np.zeros_like(args[which])
    it = np.nditer(args[which], flags=['multi_index'])
    for _ in it:
        idx = it.multi_index
        hi = [v.copy() for v in args]
        lo = [v.copy() for v in args]
        hi[which][idx] += h
        lo[which][idx] -= h
        g[idx] = (f(*hi) - f(*lo)) / (2 * h)
    return g


def loss_case(name, per_sample, args, names, extra):
    """Values for 'none', 'mean' and 'sum', gradients of the mean and of a weighted sum."""
    B = args[0].shape[0]
    w = np.linspace(0.5, 1.5, B)  # upstream gradient for reduction 'none'
    return {
        'name': name,
        **extra,
        'inputs': {k: pack(v) for k, v in zip(names, args)},
        'none': per_sample(*args).tolist(),
        'mean': float(per_sample(*args).mean()),
        'sum': float(per_sample(*args).sum()),
        'upstream': w.tolist(),
        'gradMean': {k: pack(numgrad(lambda *a: per_sample(*a).mean(), args, i)) for i, k in enumerate(names)},
        'gradWeighted': {k: pack(numgrad(lambda *a: (w * per_sample(*a)).sum(), args, i)) for i, k in enumerate(names)},
    }


# ================================================================ build cases
OUT = 3
cases = []


def add(name, graph, config, params, expected, **extra):
    cases.append({'name': name, 'graph': graph, 'config': config,
                  'params': {k: pack(v) for k, v in params.items()},
                  'expected': pack(expected), **extra})


for g in ['sym', 'base', 'partialLoops']:
    s, t = edges(g)
    for K, lam, norm in [(1, 2.0, 'sym'), (3, 2.0, 'sym'), (4, 1.5, 'sym'), (3, 2.0, 'rw')]:
        Ws, b = [param(F, OUT) for _ in range(K)], param(OUT)
        add(f'cheb_K{K}_{norm}_lambda{lam}', g, {'K': K, 'lambdaMax': lam, 'normalization': norm},
            {**{f'weight_{k}': Ws[k] for k in range(K)}, 'bias': b}, cheb(s, t, X, Ws, b, lam, norm))

    for aggr in ['max', 'mean', 'sum']:
        W1, b1, W2, b2 = param(2 * F, 5), param(5), param(5, OUT), param(OUT)
        add(f'edge_{aggr}', g, {'aggregation': aggr, 'hiddenChannels': 5},
            {'mlp_weight1': W1, 'mlp_bias1': b1, 'mlp_weight2': W2, 'mlp_bias2': b2},
            edgeconv(s, t, X, W1, b1, W2, b2, aggr))

    for normalize in [True, False]:
        Ws, b = [param(F, OUT) for _ in range(3)], param(OUT)
        add(f'tag_K2_{"norm" if normalize else "raw"}', g, {'K': 2, 'normalize': normalize},
            {**{f'weight_{k}': Ws[k] for k in range(3)}, 'bias': b}, tag(s, t, X, Ws, b, normalize))

    types = np.array([i % 2 for i in range(len(s))])
    for aggr in ['mean', 'sum', 'max']:
        W, root, b = param(2, F, OUT), param(F, OUT), param(OUT)
        add(f'rgcn_{aggr}', g, {'numRelations': 2, 'aggr': aggr},
            {'weight': W, 'root': root, 'bias': b}, rgcn(s, t, types, X, W, root, b, aggr),
            edgeType=types.tolist())
    basis, coeff, root, b = param(2, F, OUT), param(3, 2), param(F, OUT), param(OUT)
    types3 = np.array([i % 3 for i in range(len(s))])
    add('rgcn_basis', g, {'numRelations': 3, 'numBases': 2, 'aggr': 'mean'},
        {'basis': basis, 'coeff': coeff, 'root': root, 'bias': b},
        rgcn(s, t, types3, X, np.einsum('rb,bio->rio', coeff, basis), root, b, 'mean'),
        edgeType=types3.tolist())

pools = []
for g in ['sym', 'base', 'partialLoops']:
    s, t = edges(g)
    for ratio, act in [(0.5, 'tanh'), (0.34, 'sigmoid'), (0.8, 'tanh')]:
        p = param(F)
        pools.append({'name': f'topk_{ratio}_{act}', 'graph': g, 'ratio': ratio, 'nonlinearity': act,
                      'proj': pack(p.reshape(F, 1)), **topk(s, t, X, p, ratio, act)})

gate = param(N)
readouts = []
for label, batch in [('single', np.zeros(N, dtype=int)), ('batched', np.array([0, 0, 0, 1, 1, 2]))]:
    for kind in ['mean', 'max', 'sum', 'attention']:
        readouts.append({'name': f'{kind}_{label}', 'kind': kind, 'batched': label == 'batched',
                         'batch': batch.tolist(), 'gate': gate.tolist(),
                         'expected': pack(readout(X, batch, kind, gate))})

B, D = 4, 3
a, o = param(B, D), param(B, D)
p_, n_ = param(B, D), param(B, D)
losses = [
    # distances here are about 0.5 to 1.7, so margin 1.2 leaves some negative pairs inside
    # the margin and some outside, all well away from the kink
    loss_case('contrastive', lambda a, o: contrastive(a, o, np.array([0, 1, 1, 0]), 1.2), [a, o],
              ['anchor', 'other'], {'labels': [0, 1, 1, 0], 'margin': 1.2}),
    loss_case('triplet_p2', lambda a, p, n: triplet(a, p, n, 1.0, 2), [a, p_, n_],
              ['anchor', 'positive', 'negative'], {'margin': 1.0, 'p': 2}),
    loss_case('triplet_p1', lambda a, p, n: triplet(a, p, n, 1.0, 1), [a, p_, n_],
              ['anchor', 'positive', 'negative'], {'margin': 1.0, 'p': 1}),
    loss_case('infonce_shared', lambda a, p, n: infonce(a, p, n, 0.5), [a, p_, param(5, D)],
              ['anchor', 'positive', 'negatives'], {'temperature': 0.5}),
    loss_case('infonce_per_sample', lambda a, p, n: infonce(a, p, n, 0.5), [a, p_, param(B, 2, D)],
              ['anchor', 'positive', 'negatives'], {'temperature': 0.5}),
]
for c in losses:
    c['distances'] = {
        'anchor_other': np.linalg.norm(a - o, axis=1).tolist(),
    } if c['name'] == 'contrastive' else {}

json.dump({'N': N, 'F': F, 'x': X.ravel().tolist(), 'graphs': GRAPHS, 'cases': cases,
           'pools': pools, 'readouts': readouts, 'losses': losses}, sys.stdout)
