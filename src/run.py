"""Forecast zone occupancy 1h ahead, then choose tariffs. Run: python src/run.py"""
import numpy as np, pandas as pd
from scipy.optimize import linprog
from sklearn.ensemble import HistGradientBoostingRegressor

occ = pd.read_csv("data/occupancy.csv", index_col=0)
price = pd.read_csv("data/price.csv", index_col=0)
info = pd.read_csv("data/information.csv").set_index("grid")
t = pd.read_csv("data/time.csv", encoding="utf-8-sig")
ts = pd.DatetimeIndex(pd.to_datetime(t[["year","month","day","hour","minute","second"]]))
occ.index = price.index = ts
occ, price = occ.resample("1h").mean(), price.resample("1h").mean()
cap = info.loc[occ.columns.astype(int), "count"].to_numpy(float)
assert not occ.isna().any().any() and not price.isna().any().any()
print("share of zone-hours above listed capacity:", (occ.to_numpy() > cap).mean())
u = occ / cap

# features use only information up to t-1
feats = {f"lag{k}": u.shift(k) for k in (1,2,3,24,168)}
feats["roll24"] = u.shift(1).rolling(24).mean()
feats["price_lag1"] = price.shift(1)
X = pd.DataFrame({k: v.stack(future_stack=True) for k,v in feats.items()})
X["hour"] = X.index.get_level_values(0).hour
X["dow"] = X.index.get_level_values(0).dayofweek
X["cap"] = np.tile(cap, len(u))
y = u.stack(future_stack=True)
when = X.index.get_level_values(0)
start = ts[-1].normalize() - pd.Timedelta(days=5)   # last 6 days = test
tr = (when < start) & X.notna().all(axis=1)
te = when >= start
model = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, random_state=0)
model.fit(X[tr], (y - X.lag1)[tr])                  # predict the change from last hour
preds = {"persistence": X.lag1[te], "same_hour_yesterday": X.lag24[te],
         "gradient_boosting": (X.lag1[te] + model.predict(X[te])).clip(0)}
rows = []
for n,p in preds.items():
    e = p - y[te]
    rows.append((n, e.abs().mean(), np.sqrt((e**2).mean()), 1-(e**2).sum()/((y[te]-y[te].mean())**2).sum()))
fc = pd.DataFrame(rows, columns=["model","MAE","RMSE","R2"]); fc.to_csv("results/forecast.csv", index=False)
print(fc.round(4).to_string(index=False))

# tariff LP, one per hour
M = np.array([0.9, 1.0, 1.1]); TARGET = 0.85
actual = occ[occ.index >= start].to_numpy()
pr = price[price.index >= start].to_numpy()
N = actual.shape[1]
A_eq = np.zeros((N, 3*N))
for i in range(N): A_eq[i, 3*i:3*i+3] = 1

def plan(d, p, e):
    resp = 1 + e*(M-1)
    over = np.maximum(d[:,None]*resp - TARGET*cap[:,None], 0)
    cost = over + 0.01*np.abs(M-1)                  # avoid pointless price changes
    w = (d[:,None]*p[:,None]*(M-1)).ravel()         # demand-weighted price change
    r = linprog(cost.ravel(), A_ub=np.vstack([w,-w]), b_ub=[0,0], A_eq=A_eq,
                b_eq=np.ones(N), bounds=(0,1), method="highs")
    assert r.success, r.message
    return M[r.x.reshape(N,3).argmax(1)]            # rounded: price rule holds only approximately

sources = {"perfect_info": actual}
for n,p in preds.items(): sources[n] = p.to_numpy().reshape(actual.shape)*cap
out = []
for e in (-0.1, -0.3, -0.5):
    base = np.maximum(actual - TARGET*cap, 0).sum()
    for n,d in sources.items():
        m = np.array([plan(d[h], pr[h], e) for h in range(len(actual))])
        new = actual*(1+e*(m-1))
        out.append((e, n, 100*(1-np.maximum(new-TARGET*cap,0).sum()/base),
                    100*((new*pr*m).sum()/(actual*pr).sum()-1), 100*(new.sum()/actual.sum()-1)))
op = pd.DataFrame(out, columns=["elasticity","planned_with","overflow_cut_%","revenue_change_%","demand_change_%"])
op.to_csv("results/optimisation.csv", index=False)
print(op.round(2).to_string(index=False))
