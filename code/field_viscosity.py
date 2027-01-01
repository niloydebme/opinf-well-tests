"""
Gas viscosity of the field model (Lee et al. correlation, gas gravity 0.67 at 282 F) at the fitted
reservoir pressure, against the 0.036 cP reported by Kikani and Pedrosa (1991) (Sec. 6).
Writes data/results/field_viscosity.json.
"""
import json
from gaspvt import GasPVT

from paths import RESULTS
pstar = json.load(open(RESULTS / "field_late_fit.json"))['fits'][0]['est']['pstar']
pvt = GasPVT(0.67, 282.0, p_max=15000)
out = dict(pstar=float(pstar), mu_model_cp=float(pvt.at('mu', pstar)), mu_reported_cp=0.036,
           mu_at_pi_cp=float(pvt.at('mu', 12020.0)))
json.dump(out, open(RESULTS / "field_viscosity.json", "w"), indent=1)
print(out)
