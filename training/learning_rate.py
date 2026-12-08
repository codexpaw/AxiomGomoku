"""Learning-rate clocks for regular and credit-limited rounds."""
import math


def round_warmup(total_steps):
    return min(500, max(5, int(total_steps) // 20))


def round_lr_factor(elapsed, total_steps, warmup_steps):
    if elapsed < warmup_steps:
        return 0.1 + 0.9 * elapsed / warmup_steps
    progress = min(1., max(0., (elapsed - warmup_steps) / max(1, total_steps - warmup_steps)))
    return 0.1 + 0.45 * (1.0 + math.cos(math.pi * progress))


class CreditRoundSchedule:
    """Follow the training round, but ramp the first actual Killer updates.

    No credits means no optimizer step, and does not advance the update ramp.
    Once updates resume, the cosine envelope uses the elapsed round instead
    of needing one Killer update for every elapsed main-model step.
    """
    FIRST_UPDATES = 5

    def __init__(self, optimizer, default_lr, total_steps, main_elapsed=None, saved=None):
        self.optimizer = optimizer
        self.total_steps = max(1, int(total_steps))
        self.standalone = main_elapsed is None
        updates = int(saved.get("last_epoch", 0)) if saved else 0
        self.elapsed = max(0, min(self.total_steps, updates if self.standalone else int(main_elapsed)))
        self.last_epoch = max(0, min(updates, self.elapsed))
        # Very short rounds must still reach a meaningful decay coordinate.
        self.warmup_steps = min(round_warmup(self.total_steps), max(1, self.total_steps - 1))
        self.base_lrs = tuple(g.get("base_lr", default_lr) for g in optimizer.param_groups)
        for grp, lr in zip(optimizer.param_groups, self.base_lrs):
            grp["initial_lr"] = lr
        self._set_lr(self.elapsed)

    def _set_lr(self, elapsed):
        ramp = 0.1 + 0.9 * min(1., self.last_epoch / self.FIRST_UPDATES)
        envelope = round_lr_factor(elapsed, self.total_steps, self.warmup_steps)
        factor = min(ramp, envelope)
        for grp, lr in zip(self.optimizer.param_groups, self.base_lrs):
            grp["lr"] = lr * factor

    def prepare(self, main_round_step):
        if main_round_step is not None:
            use_elapsed = max(self.elapsed, min(self.total_steps - 1, int(main_round_step) - 1))
        else:
            use_elapsed = self.elapsed
        self._set_lr(use_elapsed)

    def step(self, main_round_step=None):
        self.last_epoch += 1
        self.elapsed = min(self.total_steps, max(self.elapsed, int(main_round_step))
                           if main_round_step is not None else self.elapsed + 1)
        self._set_lr(self.elapsed)

    def state_dict(self):
        return {"schema_version": 1, "last_epoch": self.last_epoch,
                "elapsed": self.elapsed, "total_steps": self.total_steps}
