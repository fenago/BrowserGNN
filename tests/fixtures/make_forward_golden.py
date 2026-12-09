"""Generates forward_golden.json: expected layer outputs for the value tests.

The expected values do NOT come from BrowserGNN. They come from the float64
NumPy functions below, which re-implement the documented semantics of
PyTorch Geometric's GCNConv, GATConv, SAGEConv and GINConv (including
add_remaining_self_loops for GCN and remove+add self-loops for GAT).

Input: a dump with fixed inputs and layer parameters (x, graphs, per-case params).
Usage: python3 make_forward_golden.py forward_out.json > forward_golden.json
"""
import json, sys
import numpy as np

d = json.load(open(sys.argv[1]))
N, F = d['N'], d['F']
X = np.array(d['x'], dtype=np.float64).reshape(N, F)
P = lambda o, k: np.array(o['params'][k]['data'], dtype=np.float64).reshape(o['params'][k]['shape'])


def remaining_self_loops(s, t):
    """PyG add_remaining_self_loops (unweighted): drop every existing self-loop,
    then add exactly one self-loop per node."""
    keep = [(a, b) for a, b in zip(s, t) if a != b]
    s = [a for a, _ in keep] + list(range(N))
    t = [b for _, b in keep] + list(range(N))
    return np.array(s), np.array(t)


def gcn(o, s, t, x):
    s, t = remaining_self_loops(s, t)
    deg = np.bincount(t, minlength=N).astype(float)
    dinv = deg ** -0.5
    h = x @ P(o, 'weight')
    out = np.zeros((N, h.shape[1]))
    for a, b in zip(s, t):
        out[b] += dinv[a] * dinv[b] * h[a]
    return out + P(o, 'bias')


def gat(o, s, t, concat, x):
    s, t = remaining_self_loops(s, t)
    W, A_s, A_d = P(o, 'weight'), P(o, 'att_src'), P(o, 'att_dst')
    H, C = A_s.shape
    h = (x @ W).reshape(N, H, C)
    e = (h[s] * A_s).sum(-1) + (h[t] * A_d).sum(-1)
    e = np.where(e > 0, e, 0.2 * e)
    out = np.zeros((N, H, C))
    for node in range(N):
        m = t == node
        if not m.any():
            continue
        a = np.exp(e[m] - e[m].max(0))
        a /= a.sum(0)
        out[node] = (a[:, :, None] * h[s[m]]).sum(0)
    out = out.reshape(N, H * C) if concat else out.mean(1)
    return out + P(o, 'bias')


def sage(o, s, t, agg, x):
    src = x[s]
    if agg == 'pool':
        src = np.maximum(0, src @ P(o, 'pool_weight') + P(o, 'pool_bias'))
    out = np.zeros((N, src.shape[1]))
    for node in range(N):
        m = t == node
        if not m.any():
            continue
        v = src[m]
        out[node] = {'mean': v.mean(0), 'sum': v.sum(0), 'max': v.max(0), 'pool': v.max(0)}[agg]
    return out @ P(o, 'lin_neighbor') + x @ P(o, 'lin_self') + P(o, 'bias')


def gin(o, s, t, x):
    eps = P(o, 'epsilon')[0] if 'epsilon' in o['params'] else o['eps']
    agg = np.zeros_like(x)
    for a, b in zip(s, t):
        agg[b] += x[a]
    h = np.maximum(0, ((1 + eps) * x + agg) @ P(o, 'mlp_weight1') + P(o, 'mlp_bias1'))
    return h @ P(o, 'mlp_weight2') + P(o, 'mlp_bias2')


def expected(o, scale):
    s, t = map(np.array, d['graphs'][o['graph']])
    x = X * scale
    n = o['name']
    if n.startswith('gcn'):
        return gcn(o, s, t, x)
    if n.startswith('gat'):
        return gat(o, s, t, n != 'gat_mean', x)
    if n.startswith('sage_'):
        return sage(o, s, t, n[5:], x)
    if n == 'gin':
        return gin(o, s, t, x)
    raise ValueError(n)


cases = []
for o in d['out']:
    scales = [o.get('xScale', 1)]
    if o['name'].startswith('gat'):
        scales = sorted(set(scales + [1, 50, 1000]))
    for scale in scales:
        ref = expected(o, scale)
        assert np.isfinite(ref).all(), (o['name'], scale)
        case = {'name': o['name'], 'graph': o['graph'], 'xScale': scale,
                'params': o['params'], 'shape': list(ref.shape),
                'expected': ref.reshape(-1).tolist()}
        if o.get('eps') is not None:
            case['eps'] = o['eps']
        cases.append(case)

json.dump({'N': N, 'F': F, 'x': d['x'], 'graphs': d['graphs'], 'cases': cases}, sys.stdout)
