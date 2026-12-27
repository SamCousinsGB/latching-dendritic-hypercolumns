class EarlyAbortError(RuntimeError):
    """Raised when fail_fast=True and leading biophysical indicators show a dead run."""


def check_dendritic_health(
    ep,
    rec_acc,
    p_task,
    p_dist,
    p_task0,
    p_dist0,
    mean_slp2,
    mean_va1,
    latches_per_tree,
    weights_ok,
):
    if not weights_ok:
        return "FAIL", "NaN or Inf detected in forward weights (W1/W2/W3)."

    if ep == 0:
        return "INIT", None

    if ep >= 50:
        if mean_slp2 < 0.03:
            return (
                "FAIL",
                f"Somatic readout saturated (slp2={mean_slp2:.3f} < 0.03); check W2 E/I balance.",
            )
        if mean_va1 < 5e-4:
            return (
                "FAIL",
                f"Apical credit starved (|va1|={mean_va1:.4f} < 0.0005); check unipolar sleep alignment.",
            )

    if ep >= 100 and (latches_per_tree < 0.25 or latches_per_tree > 7.40):
        return (
            "FAIL",
            f"Dendritic gate collapse (latches/tree={latches_per_tree:.2f}, target~3.00).",
        )

    if (
        ep >= 200
        and (p_dist > 34.0 or p_dist > p_dist0 + 12.0)
        and p_task < p_task0 + 3.0
    ):
        return (
            "FAIL",
            f"Captured by 4.5x distractors (Dist={p_dist:.1f}%, Task={p_task:.1f}%).",
        )

    if ep >= 500 and p_task < p_task0 + 3.0 and rec_acc < 55.0:
        return (
            "FAIL",
            f"Stalled near baseline (Acc={rec_acc:.1f}%, Task={p_task:.1f}% vs init {p_task0:.1f}%).",
        )
    if ep >= 800 and rec_acc < 56.0:
        return (
            "FAIL",
            f"3-event XOR readout failed to break chance by Ep {ep} (Acc={rec_acc:.1f}%).",
        )

    is_warn = (
        p_dist > p_dist0 + 5.0
        or mean_slp2 < 0.08
        or mean_va1 < 5e-3
        or (ep >= 200 and p_task < p_task0 + 1.0 and rec_acc < 54.0)
    )
    if is_warn:
        return "WARN", None
    if rec_acc >= 58.0 or (p_task >= p_task0 + 4.0 and p_dist <= p_dist0):
        return "GOOD", None
    return "WARM", None
