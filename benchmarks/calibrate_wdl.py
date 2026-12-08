"""Fit and evaluate only the WDL geometry readout on a frozen main checkpoint."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.gomoku_transformer import KataGoGomokuNet
from training.persistence import extend_optimizer_state, save_torch
from training.muon import MuonWithAdamW


def replay_rows(snapshot):
    for name in ("phase_full_buffers", "phase_fast_buffers"):
        for pool in snapshot[name]:
            for slot in pool["slots"]:
                page, index = divmod(int(slot), 128)
                yield pool["pages"][page][1][index]


def canonical_key(row):
    board = row["state"][:2]
    forms = [np.rot90(board, k, axes=(-2, -1)) for k in range(4)]
    return min(form.tobytes() for form in forms + [form[..., ::-1] for form in forms])


def evaluate(logits, labels, side, ply, held_out):
    prob = logits.softmax(1)[:, 0]
    exact_win = labels[:, 0].numpy() == 1
    exact_loss = labels[:, 2].numpy() == 1
    pairs = []
    for c in (False, True):
        for t in np.unique(ply):
            same = held_out & (side == c) & (ply == t)
            win = prob[same & exact_win]
            loss = prob[same & exact_loss]
            if len(win) and len(loss):
                diff = win[:, None] - loss[None, :]
                pairs.append(diff.flatten())
    diff = torch.cat(pairs)
    return {
        "cross_entropy": F.cross_entropy(logits[held_out], labels[held_out]).item(),
        "win_probability_std_pp": prob[held_out].std().item() * 100,
        "matched_pairs": len(diff),
        "matched_auc": ((diff > 0).float() + (diff == 0) * 0.5).mean().item(),
        "matched_mean_win_minus_loss_pp": diff.mean().item() * 100,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("replay", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--extracted", type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("output already exists")
    torch.set_num_threads(3)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.14, device.index)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = KataGoGomokuNet().to(device).eval()
    model.load_state_dict(checkpoint["model_state_dict"])
    with torch.no_grad():
        model.value_geometry.readout.weight.zero_()
    snapshot = torch.load(args.replay, map_location="cpu", weights_only=False)
    rows = list(replay_rows(snapshot))
    keys = sorted({canonical_key(row) for row in rows})
    rng = np.random.default_rng(232)
    held_out_keys = {keys[i] for i in rng.permutation(len(keys))[:len(keys) // 4]}
    held_out = np.array([canonical_key(row) in held_out_keys for row in rows])
    side = np.array([bool(row["state"][6].max()) for row in rows])
    ply = np.array([np.count_nonzero(row["state"][:2]) for row in rows])
    labels = torch.from_numpy(np.stack([row["wdl"] for row in rows])).float()
    features = torch.empty((len(rows), 10))
    original = torch.empty_like(labels)
    by_shape = {}
    for i, row in enumerate(rows):
        by_shape.setdefault(row["state"].shape, []).append(i)
    with torch.inference_mode():
        for indices in by_shape.values():
            for start in range(0, len(indices), args.batch):
                ids = indices[start:start + args.batch]
                states = [rows[i]["state"].astype(np.float32) *
                          (0.01 if rows[i]["state"].dtype == np.int8 else 1.0) for i in ids]
                x = torch.from_numpy(np.stack(states)).to(device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    original[ids] = model(x)["wdl_logits"].float().cpu()
                features[ids] = model.value_geometry.counts(x[:, (0, 1, 9)]).cpu()
                if start % (args.batch * 32) == 0:
                    print(f"Extracted {start + len(ids)}/{len(indices)}", flush=True)
    if args.extracted:
        np.savez(args.extracted, x=features.numpy(), logits=original.numpy(), labels=labels.numpy(),
                 side=side, ply=ply, held_out=held_out)
    readout = torch.zeros((3, features.size(1)), requires_grad=True)
    fit = ~held_out
    optim = torch.optim.LBFGS([readout], max_iter=120, line_search_fn="strong_wolfe")

    def loss():
        optim.zero_grad()
        result = F.cross_entropy(original[fit] + features[fit] @ readout.T, labels[fit])
        result = result + 0.003 * readout.square().mean()
        result.backward()
        return result

    optim.step(loss)
    calibrated = original + features @ readout.detach().T
    before = evaluate(original, labels, side, ply, held_out)
    after = evaluate(calibrated, labels, side, ply, held_out)
    metrics = {"checkpoint_step": checkpoint.get("step"), "holdout": int(held_out.sum()),
               "fit": int(fit.sum()), "before": before, "after": after,
               "weights": readout.detach().tolist()}
    print(json.dumps(metrics, indent=2), flush=True)
    if after["cross_entropy"] >= before["cross_entropy"] or after["matched_auc"] <= before["matched_auc"]:
        raise RuntimeError("Geometry readout did not improve held-out CE and ranking")

    # Preserve optimizer history. The appended readout has no prior moments.
    saved = checkpoint.get("optimizer_state_dict")
    if saved and not any(key.endswith("value_geometry.readout.weight") for key in checkpoint["model_state_dict"]):
        if "adamw" in saved:
            optimizer = MuonWithAdamW(model)
        else:
            optimizer = torch.optim.AdamW(model.parameters())
        checkpoint["optimizer_state_dict"] = extend_optimizer_state(
            optimizer, saved, model.value_geometry.readout.weight
        )
    model.value_geometry.readout.weight.data.copy_(readout.detach())
    checkpoint["model_state_dict"] = {key: value.cpu() for key, value in model.state_dict().items()}
    checkpoint["value_calibration"] = metrics
    save_torch(checkpoint, args.output)


if __name__ == "__main__":
    main()
