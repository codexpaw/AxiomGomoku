"""Optimizer skip policy shared by packed training loops."""


def skip_nonfinite_update(optimizer, scaler):
    """Reject the entire update after unscale_, even if AMP saw no bad element."""
    if scaler.is_enabled():
        # Norm overflow can occur with finite elements; conversely clipping
        # may corrupt the grads before this call. Never dispatch optimizer.step
        # based on a scan of grads that AMP may have inspected earlier.
        state = scaler.state_dict()
        state["scale"] *= state["backoff_factor"]
        state["_growth_tracker"] = 0  # standard GradScaler state_dict field
        scaler.update(new_scale=state["scale"])  # clear the unscale_ bookkeeping
        scaler.load_state_dict(state)  # restart growth after an invalid update
    optimizer.zero_grad(set_to_none=True)
