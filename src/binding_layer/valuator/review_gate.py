"""Versioned Review Gate with inspectable diffs, approve/reject, and instant rollback (Figure 11)."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from binding_layer.schema.contracts import ReviewGateProposal
from binding_layer.valuator.ewc import EWCValuator


class ReviewGate:
    """Controls all versioned anchor promotions of Valuator V and stores full rollback history."""

    def __init__(self, valuator: EWCValuator) -> None:
        self.valuator = valuator
        self._history: Dict[str, dict] = {valuator.version: valuator.clone_state()}
        self._version_order: List[str] = [valuator.version]
        self._proposals: Dict[str, ReviewGateProposal] = {}
        self._candidate_snapshots: Dict[str, dict] = {}
        self._counter = 1

    def list_versions(self) -> List[str]:
        return list(self._version_order)

    def list_proposals(self) -> List[ReviewGateProposal]:
        return list(self._proposals.values())

    def propose_current_state(self, reason_code: str, monitor_alert_count: int = 0) -> ReviewGateProposal:
        """Create an inspectable diff proposal that compares current EWC-updated V with the reviewed anchor."""
        cand_ver = f"v{len(self._version_order) + 1}.0.0"
        base_scores = self.valuator.baseline_canary_scores
        curr_scores = self.valuator.score_batch(self.valuator.canary_probes)
        abs_diff = np.abs(curr_scores - base_scores)
        flips = int(
            np.sum((base_scores >= self.valuator.approval_threshold) != (curr_scores >= self.valuator.approval_threshold))
        )
        prop = ReviewGateProposal(
            base_version=self.valuator.version,
            candidate_version=cand_ver,
            reason_code=reason_code,
            ewc_lambda=self.valuator.ewc_lambda,
            weight_l2_delta=round(self.valuator.anchor_drift_l2(), 5),
            canary_mean_abs_delta=round(float(abs_diff.mean()), 5),
            canary_max_abs_delta=round(float(abs_diff.max()), 5),
            canary_flip_count=flips,
            monitor_alert_count=monitor_alert_count,
            candidate_hash=self.valuator.net.parameter_hash(),
        )
        self._proposals[prop.update_id] = prop
        self._candidate_snapshots[prop.update_id] = self.valuator.clone_state()
        return prop

    def approve(
        self,
        update_id: str,
        reviewer_id: str,
        note: str = "",
        anchor_data: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> ReviewGateProposal:
        prop = self._proposals[update_id]
        if prop.status != "pending":
            raise ValueError(f"Proposal '{update_id}' is already {prop.status}.")
        snap = self._candidate_snapshots[update_id]
        self.valuator.restore_state(snap)
        xs, ys = anchor_data if anchor_data is not None else (None, None)
        self._counter += 1
        final_ver = f"v{len(self._version_order) + 1}.0.0"
        self.valuator.promote_reviewed_anchor(final_ver, xs=xs, ys=ys)
        self._history[final_ver] = self.valuator.clone_state()
        self._version_order.append(final_ver)
        updated = prop.model_copy(
            update={"candidate_version": final_ver, "status": "approved", "reviewer_id": reviewer_id, "review_note": note, "candidate_hash": self.valuator.checkpoint_hash}
        )
        self._proposals[update_id] = updated
        return updated

    def reject_and_restore(self, update_id: str, reviewer_id: str, note: str = "") -> ReviewGateProposal:
        prop = self._proposals[update_id]
        if prop.status != "pending":
            raise ValueError(f"Proposal '{update_id}' is already {prop.status}.")
        # Roll back live Valuator weights immediately to the base approved checkpoint
        self.valuator.restore_state(self._history[prop.base_version])
        updated = prop.model_copy(update={"status": "rejected", "reviewer_id": reviewer_id, "review_note": note})
        self._proposals[update_id] = updated
        return updated

    def rollback_to(self, version: str, reviewer_id: str = "operator", note: str = "rollback") -> None:
        if version not in self._history:
            raise KeyError(f"Unknown approved version '{version}'. Available: {self._version_order}")
        self.valuator.restore_state(self._history[version])
        for uid, prop in list(self._proposals.items()):
            if prop.candidate_version == version or prop.status == "approved" and prop.candidate_version != version:
                if prop.candidate_version in self._version_order[self._version_order.index(version) + 1 :]:
                    self._proposals[uid] = prop.model_copy(
                        update={"status": "rolled_back", "reviewer_id": reviewer_id, "review_note": note}
                    )
