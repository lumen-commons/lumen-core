"""LUM-006D: offline joint-coverage calibration and opt-in risk-aware selection.

No automatic inference of IID from live request outcomes. Frozen calibration is
conditional on the declared probe protocol, workload and regime.
"""
from itertools import combinations
import math
from lumen.rare_event_risk import upper
from lumen.resilient_routing import Router
from lumen.federated_semantic import digest


def inventory_identity(inventory):
    return digest([sorted(items) for items in inventory])


def calibrate(inventory, slots, *, regime, protocol, iid_assumed=False,
              confidence=.95, budget=.01):
    """Each slot observes ALL peers under the same fixed protocol.

    Retain simultaneous failures; use one observation per slot per group.
    An online bit means a successful, verified probe within its deadline.
    Do not use selective router logs or count individual documents as trials.
    """
    if iid_assumed is not True:
        raise ValueError("Independent stationary slots must be explicitly assumed")
    if not all(isinstance(s,str) and s.strip() for s in (regime,protocol)):
        raise ValueError("Missing regime or protocol")
    if not (math.isfinite(confidence) and 0<confidence<1 and
            math.isfinite(budget) and 0<budget<1):
        raise ValueError("Invalid confidence or risk budget")
    count=len(inventory)
    if not 1<=count<=8:
        raise ValueError("Pilot supports one to eight peers")
    inventory=[set(x) for x in inventory]
    target=set().union(*inventory)
    if not target or not slots:
        raise ValueError("Empty inventory or calibration trace")
    if any(type(s) is not int or not 0<=s<1<<count for s in slots):
        raise ValueError("Invalid complete-slot bitmask")
    groups=[g for k in range(1,count+1) for g in combinations(range(count),k)
            if set().union(*(inventory[i] for i in g))==target]
    # Simultaneous one-sided bounds, including selection among candidate groups.
    per_confidence=1-(1-confidence)/len(groups)
    reports=[]
    for group in groups:
        events=sum(set().union(*(inventory[i] for i in group if mask & (1<<i)))!=target
                   for mask in slots)
        bound=upper(len(slots),events,per_confidence)
        reports.append({"group":list(group),"trials":len(slots),"failures":events,
                        "empirical":events/len(slots),"upper":bound,
                        "within_budget":bound<=budget})
    return {"inventory_sha256":inventory_identity(inventory),"regime":regime,
            "protocol":protocol,"iid_assumed":True,"confidence":confidence,
            "per_group_confidence":per_confidence,"budget":budget,
            "scope":"frozen joint probe slots; not verified real-world reliability",
            "groups":reports}


class RiskAwareRouter(Router):
    """Experimental subclass. Shadow by default, never silently certifies fallback."""

    def __init__(self,*args,calibration,regime,protocol,mode="shadow",**kwargs):
        super().__init__(*args,**kwargs)
        if mode not in ("shadow","prefer"):
            raise ValueError("Invalid risk mode")
        if (calibration["inventory_sha256"]!=inventory_identity(self.inventory)
                or calibration["regime"]!=regime or calibration["protocol"]!=protocol
                or calibration["iid_assumed"] is not True):
            raise ValueError("Calibration context mismatch")
        self.calibration=calibration
        self.mode=mode
        self.audit=[]
        self.valid=True

    def update_endpoint(self,i,port):
        super().update_endpoint(i,port)
        # New endpoint means previous calibration is not transferable by default.
        self.valid=False

    def select(self,candidates,covered):
        baseline=super().select(candidates,covered)
        eligible=set(candidates)
        # A partial recovery wave is not the fixed full-group experiment.
        options=[r for r in self.calibration["groups"]
                 if self.valid and not covered and set(r["group"])<=eligible
                 and r["within_budget"]]
        best=min(options,key=lambda r:(len(r["group"]),sum(
            self.peers[i].ewma if self.peers[i].ewma is not None else .05
            for i in r["group"]),r["upper"],r["group"])) if options else None
        proposed=best["group"] if best else baseline
        selected=proposed if self.mode=="prefer" else baseline
        self.audit.append({"baseline":baseline,"proposed":proposed,"selected":selected,
                           "status":"conditional_candidate" if best else "unassessed_fallback",
                           "candidate_upper":best["upper"] if best else None,
                           "conditional_budget":self.calibration["budget"],
                           "calibration_valid":self.valid})
        return list(selected)

    def search(self,q,k=3):
        self.audit=[]
        result=super().search(q,k)
        result["risk_audit"]={"mode":self.mode,"decisions":self.audit,
                              "confidence":self.calibration["confidence"],
                              "regime":self.calibration["regime"],
                              "risk_guaranteed":False,
                              "note":"Conditional calibration only; no end-to-end guarantee."}
        return result
