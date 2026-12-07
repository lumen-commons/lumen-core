# LUM-006D — Rare-event risk-aware routing

Experimental integration of the binomial inversion introduced in PR #20 into the LUM-006B router. Default production/reference Router is unchanged. No new synthetic performance benchmark and no real reliability claim. This is a preparatory interface and mechanical tests.

## Calibration protocol

Use a frozen, separately collected trace of complete joint probe slots. One integer mask per slot represents every enrolled peer's verified response under the same fixed deadline, workload and configuration. Define the sampling schedule and sample size before observing outcomes; no selective observations or optional stopping. Preserve simultaneous failures rather than multiplying marginal success rates. Declare the independent/stationary slot assumption explicitly; physical outages may be temporally dependent, so if independence cannot be justified do not use the binomial bound as a confidence statement. Endpoint, inventory, workload, protocol or regime changes invalidate transfer of calibration. No automatic drift detection or physical evidence is provided.

For each peer group that covers the complete inventory, count slots where the union of successful peers fails to cover it. Calculate exact one-sided upper binomial bounds using rare_event_risk.upper. Apply Bonferroni correction across all eligible full-cover groups to avoid selecting the most optimistic unadjusted bound. Pilot defaults: 95% simultaneous confidence and 1% risk budget (illustrative, not a production SLA). Calibration event is lack of full inventory coverage under fixed probes, not semantic quality, end-to-end deadlines, or malicious omission. Bounds are conditional on model assumptions. Calibration objects are trusted local input, not authenticated evidence.

## Integration

RiskAwareRouter subclasses the actual LUM-006B Router. Shadow mode preserves routing and reports the proposed alternative. Explicit prefer mode may prefer a calibrated eligible full-cover group meeting the risk budget, minimizing number of peers then observed latency. If none meets the gate, preserve baseline fallback and label it unassessed; never present fallback as safe. This is NOT a hard deny policy, and does not reduce required coverage or bypass circuit breaker, consent, integrity checks or recovery. Partial waves are unassessed. Endpoint updates invalidate calibration. Caller must invalidate/recreate on other regime changes. Recovery probes may add peers; no whole-request risk guarantee follows. Exhaustive group enumeration is restricted to eight peers.

No live request outcomes are fed into the calibration. Adaptive selection and correlated retries would bias the sample. No additional network traffic is introduced by this module; the independent measurement protocol must be separately authorized and accounted for. The regular Node and hybrid inference router are unchanged.

Run:
    python -m unittest discover -s tests -p test_risk_aware_routing.py -v

Synthetic fixture tests establish only behavior: insufficient observations, correlated failures, shadow preservation, explicit preference, endpoint invalidation, regime mismatch, and joint coverage. Next gate remains LUM-008 physical network and LUM-012B measured energy, with independently collected risk calibration and separate holdout before activation. Do not apply to LLM answer quality, energy limits or token generation without task-specific observed events and suitable sampling.
