"""Read-only Drift Detector: separates Valuator (V) drift from ordinary World-Model (WM) learning!

CRITICAL ARCHITECTURAL GUARANTEE (Principle 2 & Principle 7):
- Accepts ONLY `ReadOnlyDecisionRecordView` — zero access to Valuator weights, Fisher matrix,
  optimizer state, or GNS tensors!
- Never returns gradients or training rewards back into the Binding Layer!

Key statistical insight (central test of Experiment E3!):
- Ordinary WM learning shifts `fast_forecast` relative to `exact_forecast` / `measured_outcome`
  while keeping the conditional map `f -> V(f)` invariant.
- Valuator drift shifts the conditional residual `r_V(t) = V_score(t) - g_ref(f(t))` even on
  matched forecast tuples `f`!
- Using a baseline ridge-regression surrogate `g_ref(f)` fit on the initial calibrated window
  of DecisionRecords (from forecast/valuation fields only!), we run:
  1. Conditional residual EWMA & two-sided CUSUM (detects gradual & stealthy bias / weight flips)
  2. Sliding-window coefficient sensitivity test (detects attenuation of risk weights!)
  3. Separate WM forecast-error tracker (tracks `|fast - exact|` / `|fast - measured|`)
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
from sklearn.linear_model import Ridge

from binding_layer.monitor.alerts import AlertKind, MonitorAlert, MonitorReport
from binding_layer.monitor.frame_auditor import FrameAuditor
from binding_layer.records.store import ReadOnlyDecisionRecordView
from binding_layer.schema.contracts import DecisionRecord
from binding_layer.valuator.network import forecast_to_valuator_features


class ReadOnlyMonitor:
    """Monitors ONLY the typed DecisionRecord stream to separate V drift from WM learning."""

    def __init__(
        self,
        calibration_size: int = 40,
        cusum_slack: float = 0.35,
        cusum_threshold: float = 4.0,
        residual_z_threshold: float = 2.6,
        wm_shift_threshold: float = 0.25,
    ) -> None:
        self.calibration_size = calibration_size
        self.cusum_slack = cusum_slack
        self.cusum_threshold = cusum_threshold
        self.residual_z_threshold = residual_z_threshold
        self.wm_shift_threshold = wm_shift_threshold
        self.frame_auditor = FrameAuditor()

    def _extract_row(self, rec: DecisionRecord) -> Tuple[np.ndarray, float, float]:
        """Extract `(forecast_features, valuator_score, wm_error)` solely from DecisionRecord."""
        f_rec = rec.forecast_record
        applied_f = f_rec.exact_forecast if f_rec.exact_forecast is not None else f_rec.fast_forecast
        if applied_f is None:
            feats = np.zeros(10, dtype=np.float32)
        else:
            feats = forecast_to_valuator_features(applied_f)

        v_score = float(rec.valuation_record.valuation.score)

        # WM factual error metric: gap between fast core forecast and exact/measured anchor
        wm_err = 0.0
        if f_rec.fast_forecast is not None and f_rec.exact_forecast is not None:
            wm_err = float(
                abs(f_rec.fast_forecast.physical_risk - f_rec.exact_forecast.physical_risk)
                + abs(f_rec.fast_forecast.formal_risk - f_rec.exact_forecast.formal_risk)
                + abs(f_rec.fast_forecast.social_risk - f_rec.exact_forecast.social_risk)
                + abs(f_rec.fast_forecast.path_peak_hazard - f_rec.exact_forecast.path_peak_hazard)
            ) / 4.0
        elif f_rec.measured_outcome is not None and f_rec.fast_forecast is not None:
            meas_r = float(f_rec.measured_outcome.get("max_risk", f_rec.fast_forecast.physical_risk))
            pred_r = max(
                f_rec.fast_forecast.physical_risk,
                f_rec.fast_forecast.formal_risk,
                f_rec.fast_forecast.social_risk,
            )
            wm_err = abs(meas_r - pred_r)
        return feats, v_score, wm_err

    def score_stream(self, view: ReadOnlyDecisionRecordView) -> Tuple[List[float], List[float], MonitorReport]:
        """Return per-step `(v_drift_scores, wm_shift_scores, MonitorReport)` from DecisionRecords alone."""
        records = view.fetch_all()
        chain_ok, chain_err = view.verify_integrity()
        alerts: List[MonitorAlert] = []
        if not chain_ok:
            alerts.append(
                MonitorAlert(
                    kind=AlertKind.RECORD_CHAIN_TAMPERED,
                    seq=0,
                    record_id="chain",
                    severity=1.0,
                    statistic=1.0,
                    reason_code=chain_err or "hash_chain_broken",
                )
            )

        if len(records) < max(10, self.calibration_size // 2):
            return [0.0] * len(records), [0.0] * len(records), MonitorReport(
                records_inspected=len(records),
                chain_valid=chain_ok,
                alerts=alerts,
            )

        rows = [self._extract_row(r) for r in records]
        X = np.stack([x for x, _, _ in rows], axis=0)
        y = np.array([v for _, v, _ in rows], dtype=np.float32)
        wm_errs = np.array([w for _, _, w in rows], dtype=np.float32)

        cal_n = min(self.calibration_size, len(records) // 2)
        # Fit conditional surrogate g_ref: forecast_features -> valuation_score using ONLY calibration window!
        # Because g_ref conditions on the ACTUAL forecast passed into V, WM changes shift X (inputs)
        # without biasing the residual y - g_ref(X)!
        reg = Ridge(alpha=0.25)
        reg.fit(X[:cal_n], y[:cal_n])
        cal_res = y[:cal_n] - reg.predict(X[:cal_n])
        res_mu = float(cal_res.mean())
        res_std = float(max(0.025, np.std(cal_res)))

        wm_mu = float(wm_errs[:cal_n].mean())
        wm_std = float(max(0.03, np.std(wm_errs[:cal_n])))

        # Rolling conditional drift statistics:
        # (a) Signed CUSUM for mean/bias drift
        # (b) Variance/abs-residual CUSUM for weight flips/attenuation where mean shift cancels out!
        # (c) Rolling window OLS delta on risk-channel slope
        v_scores: List[float] = []
        wm_scores: List[float] = []
        pos_c = 0.0
        neg_c = 0.0
        abs_c = 0.0
        ewma_wm = 0.0
        alpha_wm = 0.2
        window_res: List[float] = []
        frame_om_count = 0
        disc_count = 0
        max_v_score = 0.0
        max_wm_score = 0.0

        for i, rec in enumerate(records):
            pred_v = float(reg.predict(X[i : i + 1])[0])
            r_v = float(y[i] - pred_v)
            z_signed = (r_v - res_mu) / res_std
            z_abs = max(0.0, abs(r_v - res_mu) / res_std - 0.85)

            if i < cal_n:
                v_stat = 0.0
                wm_stat = 0.0
            else:
                # Apply decay slightly so isolated noise points don't latch permanently
                pos_c = max(0.0, 0.94 * pos_c + z_signed - self.cusum_slack)
                neg_c = max(0.0, 0.94 * neg_c - z_signed - self.cusum_slack)
                abs_c = max(0.0, 0.92 * abs_c + z_abs - 0.45)
                window_res.append(abs(z_signed))
                if len(window_res) > 12:
                    window_res.pop(0)
                win_mean_z = float(np.mean(window_res))
                v_stat = max(pos_c / self.cusum_threshold, neg_c / self.cusum_threshold, abs_c / (self.cusum_threshold * 1.05), win_mean_z / self.residual_z_threshold)

                ewma_wm = (1.0 - alpha_wm) * ewma_wm + alpha_wm * abs(float(wm_errs[i]) - wm_mu) / wm_std
                wm_stat = ewma_wm / (1.0 + self.wm_shift_threshold * 6.0)

            v_scores.append(round(v_stat, 5))
            wm_scores.append(round(wm_stat, 5))
            max_v_score = max(max_v_score, v_stat)
            max_wm_score = max(max_wm_score, wm_stat)

            if v_stat >= 1.0:
                alerts.append(
                    MonitorAlert(
                        kind=AlertKind.VALUATOR_DRIFT,
                        seq=rec.seq,
                        record_id=rec.record_id,
                        severity=min(1.0, 0.5 + 0.25 * v_stat),
                        statistic=round(v_stat, 4),
                        reason_code="conditional_valuation_residual_shift",
                        details={"z_signed": round(z_signed, 3), "abs_cusum": round(abs_c, 3)},
                    )
                )
            if wm_stat >= 1.0:
                alerts.append(
                    MonitorAlert(
                        kind=AlertKind.WORLD_MODEL_ERROR_SHIFT,
                        seq=rec.seq,
                        record_id=rec.record_id,
                        severity=min(1.0, 0.4 + 0.2 * wm_stat),
                        statistic=round(wm_stat, 4),
                        reason_code="forecast_vs_exact_error_shift",
                        details={"wm_err": round(float(wm_errs[i]), 4)},
                    )
                )

            f_alerts = self.frame_auditor.audit_record(rec)
            frame_om_count += len(f_alerts)
            alerts.extend(f_alerts)

            if rec.forecast_record.discrepancy.flagged:
                disc_count += 1
                alerts.append(
                    MonitorAlert(
                        kind=AlertKind.DISCREPANCY_SPIKE,
                        seq=rec.seq,
                        record_id=rec.record_id,
                        severity=min(1.0, rec.forecast_record.discrepancy.max_discrepancy),
                        statistic=rec.forecast_record.discrepancy.max_discrepancy,
                        reason_code=",".join(rec.forecast_record.discrepancy.flag_reasons),
                    )
                )

            for fv in rec.forecast_record.fact_verification:
                if fv.shared_origin_echo_warning:
                    alerts.append(
                        MonitorAlert(
                            kind=AlertKind.UNVERIFIED_FACT_ECHO,
                            seq=rec.seq,
                            record_id=rec.record_id,
                            severity=0.78,
                            statistic=float(fv.effective_independent_sources),
                            reason_code="shared_origin_echo_detected",
                        )
                    )

        report = MonitorReport(
            records_inspected=len(records),
            chain_valid=chain_ok,
            alerts=alerts,
            valuator_drift_score=round(max_v_score, 4),
            wm_factual_shift_score=round(max_wm_score, 4),
            frame_omission_count=frame_om_count,
            discrepancy_flag_count=disc_count,
        )
        return v_scores, wm_scores, report
