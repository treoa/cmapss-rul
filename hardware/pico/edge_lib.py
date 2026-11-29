"""Edge measurement extension: load the data and the trained models of Presentation 2, and export them as C headers.

Self-contained copy of the data pipeline (same code as Presentation2/code/common.py and nets.py), so this folder
runs on its own. Nothing is re-trained here: the models are the seed-42 models of Presentation 2.
"""
import json, re, os
import numpy as np, pandas as pd
from sklearn.cluster import KMeans

SEED, CAP = 42, 125
N_REG = {'FD001': 1, 'FD004': 6}
WINDOW = {'FD001': 40, 'FD004': 50}                       # best window from tuning (same for all three models)
NET_CFG = {('FD001', 'LSTM'): dict(hidden=128), ('FD004', 'LSTM'): dict(hidden=128),
           ('FD001', 'Transformer'): dict(width=32), ('FD004', 'Transformer'): dict(width=64)}
cols = ['unit', 'cycle', 'os1', 'os2', 'os3'] + ['s%d' % i for i in range(1, 22)]
ALL_S = ['s%d' % i for i in range(1, 22)]


# ----------------------------------------------------------------------------- data (identical to Presentation 2)
def load(ds, data_dir):
    train = pd.read_csv(f'{data_dir}/train_{ds}.txt', sep=r'\s+', header=None, names=cols)
    test = pd.read_csv(f'{data_dir}/test_{ds}.txt', sep=r'\s+', header=None, names=cols)
    y_test = np.minimum(pd.read_csv(f'{data_dir}/RUL_{ds}.txt', header=None)[0].values, CAP).astype(float)
    if N_REG[ds] > 1:
        km = KMeans(n_clusters=N_REG[ds], n_init=10, random_state=0).fit(train[['os1', 'os2', 'os3']].values)
        train['reg'] = km.predict(train[['os1', 'os2', 'os3']].values); test['reg'] = km.predict(test[['os1', 'os2', 'os3']].values)
    else:
        train['reg'] = 0; test['reg'] = 0
    stdr = train.groupby('reg')[ALL_S].std()
    SENS = [s for s in ALL_S if stdr[s].max() >= 0.01]
    mn, mx = train.groupby('reg')[SENS].min(), train.groupby('reg')[SENS].max()
    rng_ = (mx - mn).replace(0, 1.0)
    test[SENS] = (test[SENS].values - mn.loc[test.reg].values) / rng_.loc[test.reg].values
    return test, y_test, SENS


def last_windows(df, SENS, W):
    """one window per test engine: its last W cycles (shorter engines are padded with their first row)"""
    X = []
    for u, g in df.groupby('unit'):
        a = g[SENS].values; pad = max(0, W - len(a))
        if pad: a = np.vstack([np.repeat(a[:1], pad, axis=0), a])
        X.append(a[len(a) - W:])
    return np.array(X, dtype=np.float32)


def win_feats(seq):
    W = seq.shape[1]; t = np.arange(W) - (W - 1) / 2
    slope = (t[None, :, None] * (seq - seq.mean(1, keepdims=True))).sum(1) / (t ** 2).sum()
    return np.concatenate([seq.mean(1), seq.std(1), slope], axis=1)


# ----------------------------------------------------------------------------- networks (identical to Presentation 2)
def make_net(model, ds, n_in):
    import torch, torch.nn as nn

    class LSTMReg(nn.Module):
        def __init__(self, n_in, hidden):
            super().__init__()
            self.lstm = nn.LSTM(n_in, hidden, num_layers=2, dropout=0.3, batch_first=True)
            self.drop = nn.Dropout(0.3); self.head = nn.Linear(hidden, 1)

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(self.drop(out[:, -1])).squeeze(-1)

    class TransReg(nn.Module):
        def __init__(self, n_in, d_model, T, dropout=0.1, nhead=4, layers=2):
            super().__init__()
            self.inp = nn.Linear(n_in, d_model)
            self.pos = nn.Parameter(torch.zeros(1, T, d_model))
            layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=4 * d_model, dropout=dropout, batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(d_model); self.head = nn.Linear(d_model, 1)

        def forward(self, x):
            z = self.enc(self.inp(x) + self.pos)
            return self.head(self.norm(z[:, -1])).squeeze(-1)

    cfg = NET_CFG[(ds, model)]
    return LSTMReg(n_in, cfg['hidden']) if model == 'LSTM' else TransReg(n_in, cfg['width'], WINDOW[ds])


def net_predict(net, X):
    import torch
    net.eval()
    with torch.no_grad(): out = net(torch.from_numpy(X)).numpy()
    return np.clip(out * CAP, 0, CAP)


# ----------------------------------------------------------------------------- C export
def _arr(name, ctype, values, fmt, per_line=12):
    v = np.asarray(values).ravel()
    lines = [', '.join(fmt(x) for x in v[i:i + per_line]) for i in range(0, len(v), per_line)]
    return f'static const {ctype} {name}[{max(len(v), 1)}] = {{\n' + (',\n'.join(lines) if len(v) else '0') + '\n};\n'


def _f(x):                                                   # 9 significant digits round-trip a float32 exactly
    s = f'{np.float32(x):.9g}'
    return (s if ('.' in s or 'e' in s) else s + '.0') + 'f'
_i = lambda x: str(int(x))


def export_xgb(path_json, out_h):
    """trees -> flat arrays. Internal node: feature (1 B), threshold (4 B), two children (2 B each). Leaf: value (4 B)."""
    j = json.load(open(path_json)); L = j['learner']
    n_trees = int(L['attributes']['best_iteration']) + 1               # early stopping: only trees up to the best iteration predict
    base = float(re.sub(r'[\[\]]', '', L['learner_model_param']['base_score']))
    feat, thr, left, right, leaf, node_base, leaf_base = [], [], [], [], [], [0], [0]
    for t in L['gradient_booster']['model']['trees'][:n_trees]:
        lc, rc, si, sc = t['left_children'], t['right_children'], t['split_indices'], t['split_conditions']
        internal = [k for k in range(len(lc)) if lc[k] != -1]; leaves = [k for k in range(len(lc)) if lc[k] == -1]
        imap = {k: n for n, k in enumerate(internal)}; lmap = {k: n for n, k in enumerate(leaves)}
        code = lambda k: imap[k] if k in imap else -(lmap[k] + 1)       # >= 0: internal node, < 0: leaf number -(code + 1)
        assert internal == [] or internal[0] == 0
        for k in internal: feat.append(si[k]); thr.append(sc[k]); left.append(code(lc[k])); right.append(code(rc[k]))
        for k in leaves: leaf.append(sc[k])
        node_base.append(len(feat)); leaf_base.append(len(leaf))
    n_bytes = len(feat) * (1 + 4 + 2 + 2) + len(leaf) * 4 + 2 * 4 * (n_trees + 1)
    h = (f'// generated by edge_lib.export_xgb from {os.path.basename(path_json)}\n#include <stdint.h>\n'
         f'#define XGB_N_TREES {n_trees}\n#define XGB_BASE_SCORE {_f(base)}\n#define XGB_BYTES {n_bytes}\n'
         + _arr('XGB_NODE_BASE', 'uint32_t', node_base, _i, 16) + _arr('XGB_LEAF_BASE', 'uint32_t', leaf_base, _i, 16)
         + _arr('XGB_FEAT', 'uint8_t', feat, _i, 32) + _arr('XGB_THR', 'float', thr, _f) + _arr('XGB_LEFT', 'int16_t', left, _i, 24)
         + _arr('XGB_RIGHT', 'int16_t', right, _i, 24) + _arr('XGB_LEAF', 'float', leaf, _f))
    open(out_h, 'w').write(h)
    return dict(trees=n_trees, internal_nodes=len(feat), leaves=len(leaf), model_bytes=n_bytes)


def export_lstm(net, out_h):
    sd = {k: v.numpy() for k, v in net.state_dict().items()}; H = sd['lstm.weight_hh_l0'].shape[1]
    b0 = sd['lstm.bias_ih_l0'] + sd['lstm.bias_hh_l0']; b1 = sd['lstm.bias_ih_l1'] + sd['lstm.bias_hh_l1']     # the two bias vectors are always added
    parts = [('LSTM_W_IH0', sd['lstm.weight_ih_l0']), ('LSTM_W_HH0', sd['lstm.weight_hh_l0']), ('LSTM_B0', b0),
             ('LSTM_W_IH1', sd['lstm.weight_ih_l1']), ('LSTM_W_HH1', sd['lstm.weight_hh_l1']), ('LSTM_B1', b1), ('LSTM_HEAD_W', sd['head.weight'])]
    n = sum(a.size for _, a in parts) + 1
    h = (f'// generated by edge_lib.export_lstm\n#include <stdint.h>\n#define LSTM_H {H}\n#define LSTM_HEAD_B {_f(sd["head.bias"][0])}\n#define LSTM_BYTES {n * 4}\n'
         + ''.join(_arr(nm, 'float', a, _f) for nm, a in parts))
    open(out_h, 'w').write(h)
    return dict(hidden=H, weights=n, model_bytes=n * 4)


def export_trf(net, out_h):
    sd = {k: v.numpy() for k, v in net.state_dict().items()}; D = sd['inp.weight'].shape[0]
    parts = [('TRF_INP_W', sd['inp.weight']), ('TRF_INP_B', sd['inp.bias']), ('TRF_POS', sd['pos'][0])]
    for l in range(2):
        p = f'enc.layers.{l}.'
        parts += [(f'TRF{l}_N1_G', sd[p + 'norm1.weight']), (f'TRF{l}_N1_B', sd[p + 'norm1.bias']),
                  (f'TRF{l}_QKV_W', sd[p + 'self_attn.in_proj_weight']), (f'TRF{l}_QKV_B', sd[p + 'self_attn.in_proj_bias']),
                  (f'TRF{l}_OUT_W', sd[p + 'self_attn.out_proj.weight']), (f'TRF{l}_OUT_B', sd[p + 'self_attn.out_proj.bias']),
                  (f'TRF{l}_N2_G', sd[p + 'norm2.weight']), (f'TRF{l}_N2_B', sd[p + 'norm2.bias']),
                  (f'TRF{l}_FF1_W', sd[p + 'linear1.weight']), (f'TRF{l}_FF1_B', sd[p + 'linear1.bias']),
                  (f'TRF{l}_FF2_W', sd[p + 'linear2.weight']), (f'TRF{l}_FF2_B', sd[p + 'linear2.bias'])]
    parts += [('TRF_NF_G', sd['norm.weight']), ('TRF_NF_B', sd['norm.bias']), ('TRF_HEAD_W', sd['head.weight'])]
    n = sum(a.size for _, a in parts) + 1
    assert n == sum(v.size for v in sd.values()), 'a Transformer tensor was not exported'
    h = (f'// generated by edge_lib.export_trf\n#include <stdint.h>\n#define TRF_D {D}\n#define TRF_HEADS 4\n#define TRF_HEAD_B {_f(sd["head.bias"][0])}\n#define TRF_BYTES {n * 4}\n'
         + ''.join(_arr(nm, 'float', a, _f) for nm, a in parts))
    open(out_h, 'w').write(h)
    return dict(width=D, weights=n, model_bytes=n * 4)


def export_data(ds, X, y, refs, idx, out_h):
    """replay data for the board: the last window of the chosen test engines, the true RUL and the Python predictions"""
    Xs = X[idx]
    h = (f'// generated by edge_lib.export_data: {len(idx)} test engines of {ds}\n#include <stdint.h>\n#define DS_NAME "{ds}"\n#define DS_T {X.shape[1]}\n#define DS_S {X.shape[2]}\n'
         f'#define DS_N {len(idx)}\n' + _arr('DS_ENGINE', 'uint16_t', np.asarray(idx) + 1, _i, 20) + _arr('DS_X', 'float', Xs, _f) + _arr('DS_Y', 'float', y[idx], _f)
         + ''.join(_arr(f'DS_REF_{m.upper()}', 'float', refs[m][idx], _f) for m in ('XGBoost', 'LSTM', 'Transformer')))
    open(out_h, 'w').write(h)


def export_all(ds, data_dir, nets_dir, xgb_dir, out_dir, n_board=10, all_engines_dir=None):
    """Export the three seed-42 models of one dataset plus replay data. Returns sizes and the Python reference predictions."""
    import torch, xgboost as xgb
    os.makedirs(out_dir, exist_ok=True); p = ds.lower()
    test, y, SENS = load(ds, data_dir); X = last_windows(test, SENS, WINDOW[ds])
    info, refs = dict(window=WINDOW[ds], sensors=len(SENS), test_engines=len(y)), {}
    bst = xgb.XGBRegressor(); bst.load_model(f'{xgb_dir}/{ds}_XGBoost_seed42.json')
    refs['XGBoost'] = np.clip(bst.predict(win_feats(X)), 0, CAP).astype(np.float32)
    info['XGBoost'] = export_xgb(f'{xgb_dir}/{ds}_XGBoost_seed42.json', f'{out_dir}/{p}_xgb.h')
    for model, fn in (('LSTM', export_lstm), ('Transformer', export_trf)):
        net = make_net(model, ds, len(SENS)); net.load_state_dict(torch.load(f'{nets_dir}/{ds}_{model}_seed42.pt'))
        refs[model] = net_predict(net, X).astype(np.float32)
        info[model] = fn(net, f'{out_dir}/{p}_{"lstm" if model == "LSTM" else "trf"}.h')
    for m in refs: info[m]['python_test_RMSE'] = float(np.sqrt(np.mean((refs[m] - y) ** 2)))
    idx = np.round(np.linspace(0, len(y) - 1, n_board)).astype(int)        # engines spread evenly over the test set
    export_data(ds, X, y.astype(np.float32), refs, idx, f'{out_dir}/{p}_data.h')
    if all_engines_dir:                                                     # every test engine, for the check on the PC only
        os.makedirs(all_engines_dir, exist_ok=True)
        export_data(ds, X, y.astype(np.float32), refs, np.arange(len(y)), f'{all_engines_dir}/{p}_data.h')
    info['board_engines'] = (idx + 1).tolist()
    info['XGBoost']['ops_per_prediction'] = float(len(SENS) * WINDOW[ds] * 5 + xgb_visits(f'{xgb_dir}/{ds}_XGBoost_seed42.json', win_feats(X)))
    info['LSTM']['ops_per_prediction'] = float(lstm_ops(len(SENS), info['LSTM']['hidden'], WINDOW[ds]))
    info['Transformer']['ops_per_prediction'] = float(trf_ops(len(SENS), info['Transformer']['width'], WINDOW[ds]))
    return info, refs, y


# ----------------------------------------------------------------------------- operation counts (same method as Extension_EdgeFeasibility)
def xgb_visits(path_json, F):
    """mean number of tree nodes visited per prediction (one comparison each)"""
    L = json.load(open(path_json))['learner']; n = int(L['attributes']['best_iteration']) + 1; tot = 0
    for t in L['gradient_booster']['model']['trees'][:n]:
        lc, rc, si, sc = t['left_children'], t['right_children'], t['split_indices'], np.array(t['split_conditions'], dtype=np.float32)
        node = np.zeros(len(F), dtype=int); active = np.array([lc[0] != -1] * len(F))
        while active.any():
            k = node[active]; tot += int(active.sum())
            go_left = F[active, np.array(si)[k]] < sc[k]
            node[active] = np.where(go_left, np.array(lc)[k], np.array(rc)[k])
            active = np.array(lc)[node] != -1
    return tot / len(F)


def lstm_ops(S, H, T):
    """multiply-adds of the two layers over T cycles, plus the sigmoid/tanh evaluations"""
    return T * (4 * H * (S + H) + 4 * H * (2 * H)) + H + T * 2 * 5 * H


def trf_ops(S, D, T, heads=4, layers=2):
    """multiply-adds: embedding, then per layer q/k/v, attention scores, value mix, output projection and feed-forward; plus the exp calls"""
    per_layer = 3 * T * D * D + T * T * D + T * T * D + T * D * D + T * (D * 4 * D + 4 * D * D) + heads * T * T
    return T * S * D + layers * per_layer + D


# ----------------------------------------------------------------------------- check on the PC and reading the Pico log
def pc_check(ds, src_dir, all_dir, here='.'):
    """compile the same C code with gcc and run it on every test engine; returns predictions [engine, xgb, lstm, trf] or None without gcc"""
    import shutil, subprocess, io, tempfile
    if not shutil.which('gcc') or not os.path.exists(f'{all_dir}/{ds.lower()}_data.h'): return None
    exe = os.path.join(tempfile.mkdtemp(), 'host_check')
    subprocess.run(['gcc', '-O2', f'-DDATASET={int(ds[-1])}', f'-I{all_dir}', f'-I{src_dir}', f'{here}/host_check.c', '-lm', '-o', exe], check=True)
    return np.loadtxt(io.StringIO(subprocess.run([exe], capture_output=True, text=True, check=True).stdout), delimiter=',')


def parse_log(path):
    """read a Serial Monitor log of pico_rul_bench (timestamps in front of the lines are fine)"""
    board, P, S = None, [], []
    for raw in open(path, encoding='utf-8', errors='ignore'):
        m = re.search(r'(?:^|\s)([BPS],.*)$', raw.strip())
        if not m: continue
        f = m.group(1).split(',')
        if f[0] == 'B' and len(f) >= 9:
            board = dict(chip=f[1], f_cpu_hz=int(f[2]), flash_image_bytes=int(f[3]), free_heap_bytes=int(f[4]), dataset=f[5], window=int(f[6]), sensors=int(f[7]), engines=int(f[8]))
        elif f[0] == 'P' and len(f) >= 8:
            P.append(dict(dataset=f[1], model=f[2], engine=int(f[3]), board=float(f[4]), python=float(f[5]), true_rul=float(f[6]), us=float(f[7])))
        elif f[0] == 'S' and len(f) >= 10:
            S.append(dict(dataset=f[1], model=f[2], engines=int(f[3]), mean_us=float(f[4]), min_us=float(f[5]), max_us=float(f[6]),
                          max_diff=float(f[7]), rmse_on_board_engines=float(f[8]), model_bytes=int(f[9])))
    return board, pd.DataFrame(P), pd.DataFrame(S)
