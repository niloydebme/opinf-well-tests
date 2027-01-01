"""
BHP errors of the parametric models in psi (Secs. 5.2 and 5.3). Liquid: the 24 tests of
liquid_param_study.py, as the relative error times the maximum drawdown of the pressure-form FOM.
Gas: the 24 tests of gas_param.py at r = 14. Writes data/results/abs_errors.json.
"""
import json
import numpy as np
from paths import RUNS as DAT, RESULTS
P_INIT = 4500.0
liq = []
for x in json.load(open(RESULTS / "liquid_param_study.json"))['tests']:
    pw = np.load(DAT / f"{x['case']}.npz")['p_w']
    liq.append(dict(case=x['case'], err_psi=float(x['param'] * np.max(P_INIT - pw))))
gas = [dict(gas=x['gas'], sched=x['sched'], err_psi=x['err'] / 100 * x['dp'])
       for x in json.load(open(RESULTS / "gas_param.json"))['r']['14']['test']['opinf_l0']]
out = {}
for k, L in (('liquid', liq), ('gas', gas)):
    a = np.array([x['err_psi'] for x in L])
    out[k] = dict(max_psi=float(a.max()), median_psi=float(np.median(a)), tests=L)
json.dump(out, open(RESULTS / "abs_errors.json", "w"), indent=1)
print({k: (round(v['max_psi'], 3), round(v['median_psi'], 3)) for k, v in out.items()})
print(max(liq, key=lambda x: x['err_psi']))
