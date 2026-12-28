"""Le soglie del login, salvate in un file: si scelgono una volta, il login le legge e basta.

PERCHE'
    Scegliere le soglie richiede dati di cui si conosce la verita' (chi era davvero davanti alla
    webcam). Durante un login questa verita' non c'e': le soglie devono essere gia' pronte.

COSA C'E' IN QUESTO FILE
    LoginConfig     phi_bar + la StepupPolicy (t_volto, t_fuso, w, le due normalizzazioni)
    save / load     scrivono e rileggono il file JSON

ESEMPIO del file (numeri inventati)
    {"phi_bar": 0.25, "t_face": 0.59, "t_fused": 0.23, "w": 0.3,
     "norm_face": ["minmax", 0.1, 0.9], "norm_key": ["minmax", 70.0, 2700.0], "info": {...}}

MAPPA DELLE CHIAMATE
    Chi usa questo file da fuori: scripts/calibrate_demo.py, tests/test_config.py, (poi) l'API di login
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from secondlook.fusion.normalize import Normalizer
from secondlook.fusion.stepup import StepupPolicy

# decide() fa lo step-up se SRR < tau. La regola di phi_bar e' "affidabile solo se phi > phi_bar",
# cioe' SRR > 0: con tau = il piu' piccolo numero positivo anche SRR = 0 fa lo step-up.
TAU = float(np.nextafter(0.0, 1.0))


@dataclass
class LoginConfig:
    """Tutto quello che serve per decidere un login.

    phi_bar   il confine di phi: serve a calcolare l'SRR
    policy    t_volto, t_fuso, w e normalizzazioni (fusion/stepup.py)
    info      da dove vengono i numeri: persone, FAR scelto, risultati della calibrazione
    """

    phi_bar: float
    policy: StepupPolicy
    info: dict = field(default_factory=dict)

    def save(self, path: str | Path) -> None:
        p = self.policy
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "phi_bar": self.phi_bar, "t_face": p.t_face, "t_fused": p.t_fused, "w": p.w,
            "norm_face": [p.norm_face.method, p.norm_face.a, p.norm_face.b],
            "norm_key": [p.norm_key.method, p.norm_key.a, p.norm_key.b],
            "info": self.info}, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "LoginConfig":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(d["phi_bar"], StepupPolicy(TAU, d["t_face"], d["t_fused"], d["w"],
                                              Normalizer(*d["norm_face"]), Normalizer(*d["norm_key"])), d["info"])
