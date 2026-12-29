"""Rolling-origin evaluation of CRIS DSSM and benchmarks.

usage: python evaluate.py REPO_DIR OUT_DIR [--scores finbert_scores.csv] [--split 0.8]
Without --scores the sentiment input is the polarity score stored in cryptonews.csv.
With --scores (made by score_finbert.py) the input is the FinBERT score P_neg - P_pos.
"""
import argparse, ast, glob, json, os, re, sys, time
import numpy as np, pandas as pd
from numba import njit
from scipy.optimize import minimize
from scipy.stats import norm, t as tdist

ap = argparse.ArgumentParser()
ap.add_argument('repo'); ap.add_argument('out')
ap.add_argument('--scores'); ap.add_argument('--split', type=float, default=0.8)
ap.add_argument('--window', type=int, default=14); ap.add_argument('--neural', action='store_true')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

HOR = (1, 3, 7); REFIT = 7
NEWS0, END = pd.Timestamp('2021-10-12'), pd.Timestamp('2022-08-23')
EST0 = NEWS0 - pd.Timedelta(days=365)
DAYS = pd.date_range(EST0, END); T = len(DAYS)
n_al = (END - NEWS0).days + 1
FIRST = (NEWS0 - EST0).days + int(a.split * n_al) - 1      # index of first forecast origin
# pegged to a currency or metal, or a wrapped copy of bitcoin: no volatility risk of their own
PEG = {'tether', 'usd coin', 'dai', 'Binance USD', 'Fei USD', 'Neutrino USD', 'USDD', 'TrueUSD',
       'Pax Dollar', 'PAX Gold', 'wrapped bitcoin', 'Bitcoin BEP2'}

# ---------------------------------------------------------------- prices
allc, Y, RET = [], {}, {}
for f in sorted(glob.glob(os.path.join(a.repo, 'data/market/*.csv'))):
    c = os.path.basename(f)[:-4]
    if c.startswith('Current'): continue
    allc.append(c)
    m = pd.read_csv(f, parse_dates=['Date']).drop_duplicates('Date').set_index('Date')
    full = m.reindex(pd.date_range(EST0 - pd.Timedelta(days=40), END))
    hl = np.log(full.High / full.Low).where((full.High > full.Low) & (full.Low > 0))
    y = np.log(hl / (2 * np.sqrt(np.log(2))))
    Y[c] = y.reindex(DAYS); RET[c] = full.Close.pct_change(fill_method=None)
coins, drop = [], {}
for c in allc:
    y = Y[c]
    if c in PEG: drop[c] = 'pegged or wrapped asset'
    elif y[NEWS0:].notna().mean() < .99: drop[c] = 'prices missing for more than 1% of the aligned window'
    elif y[:NEWS0].notna().sum() < 60: drop[c] = 'fewer than 60 daily bars before the aligned window'
    else: coins.append(c)

# ---------------------------------------------------------------- news -> daily coin exposure
n = pd.read_csv(os.path.join(a.repo, 'data/news/cryptonews.csv'))
n['ts'] = pd.to_datetime(n.date, format='%d-%m-%Y %H:%M')
if a.scores:
    s = pd.read_csv(a.scores); n = n.merge(s[['url', 'neg', 'pos']], on='url', how='inner'); n['S'] = n.neg - n.pos
else:
    n['S'] = -n.sentiment.map(lambda s: ast.literal_eval(s)['polarity'])
raw_n = int((n.ts < END + pd.Timedelta(days=1)).sum())
n = n[n.ts < END + pd.Timedelta(days=1)].drop_duplicates(['title', 'text'])
sys.path.insert(0, a.repo)
src = open(os.path.join(a.repo, 'config.py')).read()
AL = eval(re.search(r'CRYPTO_ALIASES[^=]*=\s*(\{.*?\n\})', src, re.S).group(1), {})
pats = {}
for k, v in AL.items(): pats.setdefault(v, []).append(re.escape(k))
pats = {v: re.compile(r'\b(?:' + '|'.join(sorted(k, key=len, reverse=True)) + r')\b') for v, k in pats.items()}
txt = (n.title + ' . ' + n.text).str.lower().tolist()
M = np.array([[len(pats[c].findall(s)) if c in pats else 0 for c in allc] for s in txt], float)
tot = M.sum(1); N = len(allc)
W = np.full_like(M, 1 / N); h = tot > 0
oth = (M[h] == 0)
W[h] = .95 * M[h] / tot[h, None] + .05 * oth / oth.sum(1, keepdims=True)
di = (n.ts.dt.normalize() - EST0).dt.days.values; S = n.S.values
cnt = np.bincount(di, minlength=T).astype(float)
def daily(w): return np.stack([np.bincount(di, w[:, j] * S, T) for j in range(N)], 1) / np.maximum(cnt, 1)[:, None]
expo = pd.DataFrame(daily(W), DAYS, allc); expo_u = pd.Series(np.bincount(di, S, T) / np.maximum(cnt, 1) / N, DAYS)
ment = pd.Series((M > 0).sum(0), allc)
VAR = {c: RET[c].rolling(a.window, min_periods=a.window).var().reindex(DAYS) for c in coins}

i0 = (NEWS0 - EST0).days
def shock(c, kind):
    e, v = expo[c].values, VAR[c].fillna(0).values
    x = {'full': e * v, 'novol': e.copy(), 'volonly': v.copy(), 'uniform': expo_u.values * v, 'none': 0 * v}[kind]
    x = x.copy()
    if kind != 'volonly': x[:i0] = np.nan          # no news archive before NEWS0
    return x
def standardise(x, end):
    m, s = np.nanmean(x[:end + 1]), np.nanstd(x[:end + 1])
    return np.nan_to_num((x - m) / s if s > 0 else x * 0)

# ---------------------------------------------------------------- state space model
@njit(cache=True)
def kf(y, x, mu, phi, b, Q, R, n0, n1):
    z, P, ll = 0., Q / (1 - phi * phi), 0.
    zf, Pf = np.empty(n1), np.empty(n1)
    for t in range(n0, n1):
        if t > n0: z = phi * z + b * x[t - 1]; P = phi * phi * P + Q
        if not np.isnan(y[t]):
            v = y[t] - mu - z; F = P + R; K = P / F
            ll += -.5 * (np.log(2 * np.pi * F) + v * v / F); z += K * v; P *= 1 - K
        zf[t], Pf[t] = z, P
    return ll, zf, Pf
def unpack(p, sent):
    phi = np.tanh(p[1]); return p[0], phi, (p[4] if sent else 0.), np.exp(p[2]), np.exp(p[3])
def fit_ss(y, x, n0, n1, sent, p0=None):
    f = lambda p: -kf(y, x, *unpack(p, sent), n0, n1)[0] / (n1 - n0)
    m, v = np.nanmean(y[n0:n1]), np.nanvar(y[n0:n1]); best = None
    st = [p0] if p0 is not None else [np.r_[m, np.arctanh(g), np.log(v * .5 * (1 - g * g)), np.log(v * .5), [0.] * sent] for g in (.6, .9, .98)]
    for s in st:
        r = minimize(f, s, method='L-BFGS-B', bounds=[(None, None), (-3.8, 3.8), (-14, 3), (-14, 3)] + [(None, None)] * sent)
        if best is None or r.fun < best.fun: best = r
    return best.x
def hess(f, p):
    k = len(p); e = 1e-4 * np.maximum(1, abs(p)); H = np.empty((k, k))
    for i in range(k):
        for j in range(k):
            q = [p.copy() for _ in range(4)]
            q[0][i] += e[i]; q[0][j] += e[j]; q[1][i] += e[i]; q[1][j] -= e[j]
            q[2][i] -= e[i]; q[2][j] += e[j]; q[3][i] -= e[i]; q[3][j] -= e[j]
            H[i, j] = (f(q[0]) - f(q[1]) - f(q[2]) + f(q[3])) / (4 * e[i] * e[j])
    return H

@njit(cache=True)
def garch(r, x, w, al, be, ga, n0, n1, h0):
    h, ll = h0, 0.; H = np.empty(n1 + 1)
    for t in range(n0, n1):
        H[t] = h; ll += -.5 * (np.log(h) + r[t] * r[t] / h); h = w + al * r[t] * r[t] + be * h + ga * x[t]
    H[n1] = h
    return ll, H
def fit_garch(r, x, n0, n1, ex):
    v = np.var(r[n0:n1])
    def par(p):
        e = np.exp(np.clip(p[1:3], -30, 30)); d = 1 + e.sum()
        return np.exp(p[0]), .999 * e[0] / d, .999 * e[1] / d, (np.exp(p[3]) if ex else 0.)
    f = lambda p: -garch(r, x, *par(p), n0, n1, v)[0] / (n1 - n0)
    best = min((minimize(f, np.r_[np.log(v * .05), s, [-3.] * ex], method='Nelder-Mead', options=dict(maxiter=1500, xatol=1e-4, fatol=1e-7))
                for s in ([1., 3.], [0., 1.])), key=lambda r: r.fun)
    return par(best.x), v

# ---------------------------------------------------------------- forecasts
origins = np.arange(FIRST, T - 1); recs = []; params = []; risk = {}
SS = {'CRIS DSSM': 'full', 'DSSM, beta=0': 'none', 'A2 no volatility scaling': 'novol',
      'A3 volatility term only': 'volonly', 'A4 uniform weights': 'uniform'}
t0 = time.time(); t_cris = 0.
for c in coins:
    y = Y[c].values; n0 = int(np.argmax(~np.isnan(y))); ys = pd.Series(y).ffill()
    f22 = np.c_[ys, ys.rolling(7).mean(), ys.rolling(30, min_periods=20).mean()]
    r = (RET[c].reindex(DAYS) * 100).fillna(0).values; g0 = n0 + 1
    raw = {k: shock(c, k) for k in ('full', 'none', 'novol', 'volonly', 'uniform')}
    st = {}
    for j, o in enumerate(origins):
        n1 = o + 1
        if j % REFIT == 0:                                # everything below uses data up to day o only
            X = {k: standardise(v, o) for k, v in raw.items()}; varx = {k: np.var(X[k][i0:n1]) for k in X}
            for m, k in SS.items():
                tt = time.time(); st[m] = fit_ss(y, X[k], n0, n1, k != 'none'); t_cris += (m == 'CRIS DSSM') * (time.time() - tt)
            xf = X['full']
            if j == 0:
                p = st['CRIS DSSM']; fn = lambda q: -kf(y, xf, *unpack(q, True), n0, n1)[0]
                C = np.linalg.pinv(hess(fn, p)); J = np.array([1, 1 - np.tanh(p[1])**2, np.exp(p[2]), np.exp(p[3]), 1.])
                se = np.sqrt(np.maximum(np.diag(C), 0)) * J; u = unpack(p, True)
                p00 = fit_ss(y, X['none'], n0, n1, False)
                lr = 2 * (kf(y, xf, *u, n0, n1)[0] - kf(y, xf, *unpack(p00, False), n0, n1)[0])
                params.append(dict(coin=c, nobs=int((~np.isnan(y[n0:n1])).sum()), mu=u[0], phi=u[1], beta=u[2], Q=u[3], R=u[4],
                                   se_mu=se[0], se_phi=se[1], se_beta=se[4], se_Q=se[2], se_R=se[3], LR=lr))
            for hz in HOR:
                ok = np.arange(n0 + 20, n1 - hz); ok = ok[~np.isnan(y[ok + hz]) & ~np.isnan(f22[ok]).any(1)]
                for m, D in (('HAR', np.c_[np.ones(T), f22]), ('HAR-X', np.c_[np.ones(T), f22, xf])):
                    B, *_ = np.linalg.lstsq(D[ok], y[ok + hz], rcond=None); st[m, hz] = B, np.var(y[ok + hz] - D[ok] @ B, ddof=D.shape[1])
                ok2 = ok
                d = y[ok2 + hz] - ys.values[ok2]; st['RW', hz] = np.mean(d**2)
            ok = np.arange(n0, n1 - 1); ok = ok[~np.isnan(y[ok + 1])]
            D = np.c_[np.ones(T), ys, xf]; st['ARX'] = np.linalg.lstsq(D[ok], y[ok + 1], rcond=None)[0]
            xp = np.maximum(np.nan_to_num(raw['full']), 0); xp = xp / (xp[i0:n1].std() or 1)
            for m, ex in (('GARCH(1,1)', False), ('GARCH-X', True)):
                pr, v = fit_garch(r, xp, g0, n1, ex); xm = xp[i0:n1].mean() * ex; st[m] = pr, v, xm
                H = garch(r, xp, *pr, g0, n1, v)[1]
                for hz in HOR:                            # map the variance forecast to the log-range scale
                    def multi(h1): 
                        hh = h1
                        for _ in range(hz - 1): hh = pr[0] + (pr[1] + pr[2]) * hh + pr[3] * xm
                        return hh
                    ok = np.arange(g0 + 20, n1 - hz); ok = ok[~np.isnan(y[ok + hz])]
                    st[m, hz] = np.polyfit(.5 * np.log(multi(H[ok + 1])), y[ok + hz], 1), multi
        out = {}
        for m, k in SS.items():
            mu, phi, b, Q, R = unpack(st[m], k != 'none'); _, zf, Pf = kf(y, X[k], mu, phi, b, Q, R, n0, n1)
            z, P = phi * zf[o] + b * X[k][o], phi**2 * Pf[o] + Q
            for hz in range(1, 8):
                if hz > 1: z, P = phi * z, phi**2 * P + Q + b * b * varx[k]
                if hz in HOR: out[m, hz] = mu + z, P + R
            if m == 'CRIS DSSM': risk[c, o] = dict(z=zf[o], P=Pf[o], s=np.sqrt(Q / (1 - phi**2)), z7=z, P7=P, shock=raw['full'][o])
        aa = st['ARX']; v = ys.iloc[o]
        for hz in range(1, 8):
            v = aa[0] + aa[1] * v + (aa[2] * xf[o] if hz == 1 else 0)
            if hz in HOR: out['A5 no latent state', hz] = v, np.nan
        for m in ('GARCH(1,1)', 'GARCH-X'):
            pr, vv, xm = st[m]; h1 = garch(r, xp, *pr, g0, n1, vv)[1][n1]
            for hz in HOR: q, mult = st[m, hz]; out[m, hz] = np.polyval(q, .5 * np.log(mult(h1))), np.nan
        for hz in HOR:
            out['Persistence', hz] = ys.iloc[o], st['RW', hz]
            out['HAR', hz] = np.r_[1, f22[o]] @ st['HAR', hz][0], st['HAR', hz][1]
            out['HAR-X', hz] = np.r_[1, f22[o], xf[o]] @ st['HAR-X', hz][0], st['HAR-X', hz][1]
        for (m, hz), (mean, var) in out.items():
            if o + hz < T and not np.isnan(y[o + hz]): recs.append((c, o, hz, m, mean, var, y[o + hz]))
F = pd.DataFrame(recs, columns='coin origin h model mean var y'.split())
stat_time = time.time() - t0

# ---------------------------------------------------------------- pooled neural benchmarks
if a.neural:
    import jax, jax.numpy as jnp
    L = 22
    YS = np.stack([pd.Series(Y[c].values).ffill().values for c in coins]); YR = np.stack([Y[c].values for c in coins])
    XS = np.stack([standardise(shock(c, 'full'), FIRST) for c in coins])
    mu = np.nanmean(YS[:, :FIRST + 1], 1, keepdims=True); sd = np.nanstd(YS[:, :FIRST + 1], 1, keepdims=True); Z = (YS - mu) / sd
    def init(key, kind, d):
        k = jax.random.split(key, 12); g = lambda i, s: jax.random.normal(k[i], s) / np.sqrt(s[0])
        if kind == 'LSTM': return dict(W=g(0, (2 + d, 4 * d)), b=jnp.zeros(4 * d).at[d:2 * d].set(1.), O=g(1, (d, 3)), o=jnp.zeros(3))
        return dict(E=g(0, (2, d)), pos=.02 * jax.random.normal(k[1], (L, d)), q=g(2, (d, d)), k=g(3, (d, d)), v=g(4, (d, d)), u=g(5, (d, d)),
                    f1=g(6, (d, 2 * d)), f2=g(7, (2 * d, d)), O=g(8, (d, 3)), o=jnp.zeros(3))
    def ln(x): return (x - x.mean(-1, keepdims=True)) / jnp.sqrt(x.var(-1, keepdims=True) + 1e-5)
    def net(p, x, kind):
        if kind == 'LSTM':
            d = p['O'].shape[0]
            def step(s, xt):
                hh, cc = s; i, f, g, o = jnp.split(jnp.concatenate([xt, hh], -1) @ p['W'] + p['b'], 4, -1)
                cc = jax.nn.sigmoid(f) * cc + jax.nn.sigmoid(i) * jnp.tanh(g); hh = jax.nn.sigmoid(o) * jnp.tanh(cc); return (hh, cc), None
            z = jnp.zeros((x.shape[0], d)); (hh, _), _ = jax.lax.scan(step, (z, z), x.swapaxes(0, 1)); return hh @ p['O'] + p['o']
        e = x @ p['E'] + p['pos']; d = e.shape[-1]; B = e.shape[0]; sp = lambda m: (ln(e) @ m).reshape(B, L, 2, d // 2).swapaxes(1, 2)
        A = jax.nn.softmax(sp(p['q']) @ sp(p['k']).swapaxes(-1, -2) / np.sqrt(d / 2), -1)
        e = e + (A @ sp(p['v'])).swapaxes(1, 2).reshape(B, L, d) @ p['u']; e = e + jax.nn.gelu(ln(e) @ p['f1']) @ p['f2']
        return ln(e)[:, -1] @ p['O'] + p['o']
    def sample(lo, hi):
        ii, X_, T_ = [], [], []
        for i in range(len(coins)):
            for t in range(lo, hi):
                if np.isnan(Z[i, t - L + 1:t + 1]).any(): continue
                X_.append(np.c_[Z[i, t - L + 1:t + 1], XS[i, t - L + 1:t + 1]]); ii.append((i, t))
                T_.append([(YR[i, t + q] - mu[i, 0]) / sd[i, 0] if t + q < T else np.nan for q in HOR])
        return np.array(ii), np.array(X_, np.float32), np.array(T_, np.float32)
    VAL = FIRST - 60                                       # last 60 training days select the epoch
    _, xa, ya = sample(L, VAL - 7); _, xv, yv = sample(VAL, FIRST - 6); ia, xt_, _ = sample(FIRST, T - 1)
    for kind in ('LSTM', 'Transformer'):
        def loss(p, x, t): 
            e = net(p, x, kind) - jnp.nan_to_num(t); w = ~jnp.isnan(t); return (e**2 * w).sum() / w.sum()
        gf = jax.jit(jax.value_and_grad(loss)); lf = jax.jit(loss); best = (9e9, None)
        for d in (16, 32):
            preds, vals = [], []
            for seed in range(5):
                p = init(jax.random.PRNGKey(seed), kind, d); m = jax.tree.map(jnp.zeros_like, p); v = m; it = 0; rng = np.random.default_rng(seed); bv, bp, bad = 9e9, p, 0
                @jax.jit
                def upd(p, m, v, x, t, it):
                    l, g = jax.value_and_grad(loss)(p, x, t); m = jax.tree.map(lambda a_, b_: .9 * a_ + .1 * b_, m, g); v = jax.tree.map(lambda a_, b_: .999 * a_ + .001 * b_**2, v, g)
                    return jax.tree.map(lambda q, a_, b_: q - 1e-3 * (a_ / (1 - .9**it)) / (jnp.sqrt(b_ / (1 - .999**it)) + 1e-8), p, m, v), m, v
                for ep in range(30):
                    pm = rng.permutation(len(xa))
                    for b0 in range(0, len(pm) - 255, 256): it += 1; q = pm[b0:b0 + 256]; p, m, v = upd(p, m, v, xa[q], ya[q], it)
                    vl = float(lf(p, xv, yv))
                    if vl < bv: bv, bp, bad = vl, p, 0
                    else: bad += 1
                    if bad >= 4: break
                preds.append(np.asarray(net(bp, xt_, kind))); vals.append(bv)
            print(kind, d, 'validation loss', np.mean(vals), flush=True)
            if np.mean(vals) < best[0]: best = (np.mean(vals), np.mean(preds, 0), d)
        P_ = best[1]; rr = []
        for (i, o), pr in zip(ia, P_):
            for q, hz in enumerate(HOR):
                if o + hz < T and not np.isnan(YR[i, o + hz]): rr.append((coins[i], o, hz, kind, mu[i, 0] + sd[i, 0] * pr[q], np.nan, YR[i, o + hz]))
        F = pd.concat([F, pd.DataFrame(rr, columns=F.columns)])

# ---------------------------------------------------------------- scores
F['e2'] = (F.y - F['mean'])**2; F['ae'] = (F.y - F['mean']).abs()
assert F.groupby(['h', 'model']).size().groupby('h').nunique().eq(1).all(), 'models scored on different samples'
u = F[(F.model == 'HAR')]; tss = u.groupby('h').apply(lambda g: ((g.y - g.groupby('coin').y.transform('mean'))**2).mean(), include_groups=False)
tab = F.groupby(['h', 'model']).agg(RMSE=('e2', lambda v: np.sqrt(v.mean())), MAE=('ae', 'mean'), n=('e2', 'size')).reset_index()
tab['R2'] = 1 - tab.RMSE**2 / tab.h.map(tss); tab['identity'] = tab.RMSE**2 / (1 - tab.R2)
def dm(d, hz):                                              # Diebold-Mariano, HLN correction, on the daily cross-sectional mean
    d = d.values; n_ = len(d); e = d - d.mean(); L_ = max(hz - 1, 0)
    lrv = e @ e / n_ + 2 * sum((1 - k / (L_ + 1)) * (e[k:] @ e[:-k]) / n_ for k in range(1, L_ + 1))
    s = d.mean() / np.sqrt(lrv / n_) * np.sqrt((n_ + 1 - 2 * hz + hz * (hz - 1) / n_) / n_); return s, 2 * tdist.sf(abs(s), n_ - 1)
def dmtab(F_, col='e2', ref='CRIS DSSM'):
    res = []
    for hz in HOR:
        P_ = F_[F_.h == hz].pivot_table(index='origin', columns='model', values=col)
        for m in P_.columns.drop(ref): res.append((hz, m, *dm(P_[m] - P_[ref], hz)))
    return pd.DataFrame(res, columns=['h', 'model', 'DM', 'p'])
D = dmtab(F); tab = tab.merge(D, 'left', ['h', 'model'])
G = F.dropna(subset=['var']).copy(); sg = np.sqrt(G['var']); zz = (G.y - G['mean']) / sg
G['c80'] = abs(zz) < norm.ppf(.9); G['c95'] = abs(zz) < norm.ppf(.975)
G['crps'] = sg * (zz * (2 * norm.cdf(zz) - 1) + 2 * norm.pdf(zz) - 1 / np.sqrt(np.pi)); G['ls'] = norm.logpdf(zz) - np.log(sg)
cal = G.groupby(['h', 'model'])[['c80', 'c95', 'crps', 'ls']].mean().reset_index()
par = pd.DataFrame(params); par['t'] = par.beta / par.se_beta
top = ment[[c for c in coins]].sort_values(ascending=False)
info = dict(split=a.split, window=a.window, coins=len(coins), dropped=drop, first_origin=str(DAYS[FIRST].date()), last_target=str(END.date()), origins=len(origins),
            news_in_window=raw_n, news_used=len(n), days_with_news=int((cnt > 0).sum()), days=n_al, articles_with_coin=int(h.sum()),
            coin_days=int(sum(Y[c][NEWS0:].notna().sum() for c in coins)), nonzero_score=float((S != 0).mean()),
            beta_pos=int((par.beta > 0).sum()), beta_sig=int((par.t.abs() > 1.96).sum()), LR_sig=int((par.LR > 3.841).sum()),
            top={k: int(v) for k, v in top.head(12).items()}, sources=n.source.value_counts().to_dict(),
            stat_seconds=stat_time, cris_ms_per_fit=1e3 * t_cris / (len(coins) * len(range(0, len(origins), REFIT))), phi_median=float(par.phi.median()))
# events: the test day with the largest adverse shock, by rule
ev = []
for c in ['bitcoin', 'ethereum', 'xrp', 'BNB', 'cardano']:
    os_ = [o for o in origins if o + 7 < T]; o = max(os_, key=lambda q: risk[c, q]['shock']); q = risk[c, o]
    sg_ = lambda z: 1 / (1 + np.exp(-z / q['s'])); g = F[(F.coin == c) & (F.origin == o) & (F.model == 'CRIS DSSM')].set_index('h')
    dd = n[(n.ts.dt.normalize() == DAYS[o])]; k = M[(di == o), allc.index(c)] > 0; dd = dd[k].sort_values('S', ascending=False)
    ev.append(dict(coin=c, date=str(DAYS[o].date()), n_articles=int(k.sum()), title=dd.title.iloc[0] if len(dd) else '', risk=sg_(q['z']), P=q['P'], risk7=sg_(q['z7']),
                   lo=sg_(q['z7'] - 1.645 * q['P7']**.5), hi=sg_(q['z7'] + 1.645 * q['P7']**.5), f1=100 * np.exp(g['mean'][1]), y1=100 * np.exp(g.y[1]), f7=100 * np.exp(g['mean'][7]), y7=100 * np.exp(g.y[7])))
sub = dmtab(F[F.coin.isin(top.head(10).index)])
tab.to_csv(a.out + '/scores.csv', index=False); cal.to_csv(a.out + '/calibration.csv', index=False); par.to_csv(a.out + '/parameters.csv', index=False)
pd.DataFrame(ev).to_csv(a.out + '/events.csv', index=False); sub.to_csv(a.out + '/dm_top10.csv', index=False); dmtab(G, 'crps').to_csv(a.out + '/dm_crps.csv', index=False)
F.assign(origin=F.origin.map(lambda o: DAYS[o].date())).drop(columns=['e2', 'ae']).round(6).to_csv(a.out + '/forecasts.csv.gz', index=False)
json.dump(info, open(a.out + '/info.json', 'w'), indent=1)
pd.set_option('display.width', 200); print(json.dumps(info, indent=1)); print(tab.round(4).to_string()); print(cal.round(3).to_string())
print(par[par.coin.isin(['bitcoin', 'ethereum', 'xrp', 'BNB', 'cardano'])].round(3).to_string()); print(pd.DataFrame(ev).round(3).to_string())
print(dmtab(G, 'crps').round(3).to_string()); print(sub.round(3).to_string())
