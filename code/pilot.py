"""Five-qubit exploratory pilot, little endian. Enumerate XXX... through the last nonidentity label."""
from __future__ import annotations
import numpy as np
import json
from pathlib import Path

def unit(v: np.ndarray, eps: float=1e-12) -> np.ndarray:
    n = np.linalg.norm(v)
    if n < eps:
        raise ValueError('zero-norm vector')
    return v / n

def qubit_pairs(n: int, q: int):
    idx = np.arange(1 << n)
    bit = 1 << q
    a = idx[idx & bit == 0]
    return (a, a | bit)

def amp_encode(X: np.ndarray, n: int) -> np.ndarray:
    d = 1 << n
    if X.shape[1] != d:
        raise ValueError(f'expect {d} features for {n} qubits, got {X.shape[1]}')
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    if np.any(norms < 1e-12):
        raise ValueError('sample with ~zero norm')
    return (X / norms).astype(np.complex128)

def apply_ry(state: np.ndarray, q: int, theta: float) -> np.ndarray:
    a, b = qubit_pairs(int(np.log2(state.shape[1])), q)
    c, s = (np.cos(theta / 2.0), np.sin(theta / 2.0))
    out = state.copy()
    out[:, a] = c * state[:, a] - s * state[:, b]
    out[:, b] = s * state[:, a] + c * state[:, b]
    return out

def apply_rz(state: np.ndarray, q: int, theta: float) -> np.ndarray:
    a, b = qubit_pairs(int(np.log2(state.shape[1])), q)
    out = state.copy()
    out[:, a] *= np.exp(-0.5j * theta)
    out[:, b] *= np.exp(+0.5j * theta)
    return out

def apply_cnot(state: np.ndarray, c: int, t: int) -> np.ndarray:
    if c == t:
        raise ValueError('control == target')
    n = int(np.log2(state.shape[1]))
    idx = np.arange(1 << n)
    cmask = idx & 1 << c != 0
    tbit = 1 << t
    a = idx[cmask & (idx & tbit == 0)]
    b = a | tbit
    out = state.copy()
    out[:, a] = state[:, b]
    out[:, b] = state[:, a]
    return out

def apply_h(state: np.ndarray, q: int) -> np.ndarray:
    a, b = qubit_pairs(int(np.log2(state.shape[1])), q)
    out = state.copy()
    r = 1.0 / np.sqrt(2.0)
    out[:, a] = r * (state[:, a] + state[:, b])
    out[:, b] = r * (state[:, a] - state[:, b])
    return out

def apply_sdg(state: np.ndarray, q: int) -> np.ndarray:
    a, b = qubit_pairs(int(np.log2(state.shape[1])), q)
    out = state.copy()
    out[:, b] *= -1j
    return out

def circuit(state: np.ndarray, params: np.ndarray, n: int, layers: int) -> np.ndarray:
    needed = layers * 2 * n
    if params.size != needed:
        raise ValueError(f'need {needed} params, got {params.size}')
    out = state
    k = 0
    for _ in range(layers):
        for q in range(n):
            out = apply_ry(out, q, float(params[k]))
            k += 1
        for q in range(n):
            out = apply_rz(out, q, float(params[k]))
            k += 1
        for q in range(n):
            out = apply_cnot(out, q, (q + 1) % n)
    return out

def basis_rotate(state: np.ndarray, bases: np.ndarray, n: int) -> np.ndarray:
    out = state
    for q in range(n):
        b = int(bases[q])
        if b == 0:
            out = apply_h(out, q)
        elif b == 1:
            out = apply_sdg(out, q)
            out = apply_h(out, q)
        elif b != 2:
            raise ValueError('basis must be 0/1/2')
    return out

def build_settings(m: int, n: int, rng: np.random.Generator) -> list[np.ndarray]:
    all_sets = np.array(np.unravel_index(np.arange(3 ** n), (3,) * n)).T
    if m == 1:
        return [np.full(n, 2, dtype=int)]
    if m >= all_sets.shape[0]:
        return [all_sets[i] for i in range(all_sets.shape[0])]
    pick = rng.choice(all_sets.shape[0], size=m, replace=False)
    return [all_sets[i] for i in pick]

def auc_score(scores: np.ndarray, y: np.ndarray) -> float:
    y = np.asarray(y).astype(int)
    pos = scores[y == 1]
    neg = scores[y == 0]
    if pos.size == 0 or neg.size == 0:
        raise ValueError('need both classes')
    order = np.argsort(np.concatenate([pos, neg]), kind='mergesort')
    ranks = np.empty(order.size)
    ranks[order] = np.arange(1, order.size + 1)
    s = np.concatenate([pos, neg])
    uniq, inv = np.unique(s, return_inverse=True)
    if uniq.size < s.size:
        for u_i in range(uniq.size):
            mask = inv == u_i
            if mask.sum() > 1:
                ranks[mask] = ranks[mask].mean()
    r_pos = ranks[:pos.size].sum()
    return (r_pos - pos.size * (pos.size + 1) / 2.0) / (pos.size * neg.size)

def kfold_indices(N: int, k: int, seed: int):
    rng = np.random.default_rng(seed)
    order = rng.permutation(N)
    folds = np.array_split(order, k)
    for i in range(k):
        te = folds[i]
        tr = np.concatenate([folds[j] for j in range(k) if j != i])
        yield (tr, te)

def make_data(n: int, N_per_class: int, sigma: float, sep: float, seed: int):
    rng = np.random.default_rng(seed)
    d = 1 << n
    u0 = unit(rng.normal(size=d))
    u1 = unit(u0 + 0.8 * unit(rng.normal(size=d)))
    mu0, mu1 = (sep / 2 * u0, -sep / 2 * u1)
    X0 = mu0 + sigma * rng.normal(size=(N_per_class, d))
    X1 = mu1 + sigma * rng.normal(size=(N_per_class, d))
    return (X0, X1, (mu0, mu1))

def add_trigger(X: np.ndarray, t_hat: np.ndarray, eps: float, scale: float) -> np.ndarray:
    return X + eps * scale * t_hat[None, :]

def all_pauli_labels(n: int) -> np.ndarray:
    return np.array(np.unravel_index(np.arange(4 ** n - 1), (4,) * n)).T

def correlator_features(state: np.ndarray, settings: list[np.ndarray], shots: int, rng: np.random.Generator, n: int) -> np.ndarray:
    labels = all_pauli_labels(n)
    K = labels.shape[0]
    N = state.shape[0]
    acc = np.zeros((N, K))
    cnt = np.zeros(K)
    idx = np.arange(1 << n)
    bits = idx[:, None] >> np.arange(n)[None, :] & 1
    signs = 1 - 2 * bits
    for bases in settings:
        rot = basis_rotate(state, bases, n)
        probs = np.abs(rot) ** 2
        counts = rng.multinomial(shots, probs)
        compat = np.all((labels == bases[None, :]) | (labels == 3), axis=1)
        if not compat.any():
            continue
        L = labels[compat]
        supp = L != 3
        term = np.where(supp[:, None, :], signs[None, :, :], 1).prod(axis=2)
        est = counts / shots @ term.T
        acc[:, compat] += est
        cnt[compat] += 1
    keep = cnt > 0
    return acc[:, keep] / cnt[keep][None, :]

if __name__=="__main__":
    n=5
    cfg=dict(sep=1.2,sigma=.064,seed=3)
    X0,X1,_ = make_data(n,500,cfg['sigma'],cfg['sep'],cfg['seed'])
    t = unit(np.random.default_rng(202).normal(size=1<<n))
    X = np.vstack([X1,add_trigger(X1,t,.1,cfg['sep'])])
    y = np.repeat([0,1],500)
    params = np.random.default_rng(101).uniform(-1.2,1.2,3*2*n)
    state = circuit(amp_encode(X,n),params,n,3)
    settings = build_settings(243,n,np.random.default_rng(546))
    fold = np.zeros(1000,int)
    for j,(_,te) in enumerate(kfold_indices(1000,5,0)):
        fold[te]=j
    out = {'split_pairs':int(sum(fold[:500]!=fold[500:])), 'weights':{}}
    labels=all_pauli_labels(5)
    assert not (labels==3).all(1).any() and (labels==0).all(1).sum()==1
    F=correlator_features(state,settings,500,np.random.default_rng(803),n)
    for w in (1,2,3,4,5):
        idx = np.where(np.sum(labels!=3,axis=1)<=w)[0]
        a = F[:,idx]
        scores=np.zeros(len(y))
        for tr,te in kfold_indices(500,5,0):
            plus,minus=a[tr+500].mean(0),a[tr].mean(0)
            z=np.r_[te,te+500]
            scores[z]=(a[z]-(plus+minus)/2)@(plus-minus)
        assert len(idx)==[15,105,375,780,1023][w-1]
        out['weights'][w]=dict(count=len(idx),paired_auc=auc_score(scores,y))
    print(out)
    (Path(__file__).resolve().parents[1]/'data'/'pilot.json').write_text(json.dumps(out,indent=2))
