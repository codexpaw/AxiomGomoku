"""Opt-in full checkpoint migration. Ordinary Module.load_state_dict is untouched."""
from collections import OrderedDict
import warnings

import torch


_STEM = "token_stem."
_MAIN_QUERY = ("value_readout_head.", "auxiliary_readout_head.", "q_readout_head.")
_MAIN_CELLS = ("fill_readout_head.", "color_readout_head.", "terminal_readout_head.", "shape_readout_head.")
_MAIN_NEW = _MAIN_QUERY + _MAIN_CELLS + (
    "value_head.", "auxiliary_head.", "q_head.", "future_occupancy_head.",
    "future_color_head.", "terminal_residual_head.", "next_shape_residual_head.",
)


def _normalize(state):
    result = OrderedDict()
    for key, value in state.items():
        name = key.removeprefix("_orig_mod.")
        if name in result:
            raise RuntimeError(f"Ambiguous checkpoint key after unwrapping: {name}")
        if not isinstance(value, torch.Tensor):
            raise RuntimeError(f"Expected tensor at checkpoint key {key}")
        result[name] = value
    if hasattr(state, "_metadata"):
        # The optimized wrapper root metadata does not describe its wrapped model.
        wrapped = any(k.startswith("_orig_mod.") for k in state)
        result._metadata = OrderedDict(
            ((k.removeprefix("_orig_mod.") if k != "_orig_mod" else ""), v)
            for k, v in state._metadata.items() if not (wrapped and k == "")
        )
    return result


def _shape(value):
    return tuple(value.shape)


def _prefixes(state, prefixes):
    return {key: value for key, value in state.items() if key.startswith(prefixes)}


def _validate_shapes(state, shapes, context):
    missing = shapes.keys() - state.keys()
    unexpected = state.keys() - shapes.keys()
    wrong = {k for k in (shapes.keys() & state.keys()) if _shape(state[k]) != shapes[k]}
    issues = []
    for title, keys in (("missing", missing), ("unexpected", unexpected), ("shape mismatch", wrong)):
        if keys:
            issues.append(f"{title}: {', '.join(sorted(keys))}")
    if issues:
        raise RuntimeError(f"{context}: {'; '.join(issues)}")


def _legacy_mlp_signature(prefix, hidden, inner, output):
    return {prefix + name: shape for name, shape in (
        ("0.weight", (inner, hidden)), ("0.bias", (inner,)),
        ("2.weight", (output, inner)), ("2.bias", (output,)),
    )}


def _migrate_rope(state, expected, notes):
    key = "rope_2d.head_cross"
    axes = ["rope_2d.head_log_theta_offset_" + axis for axis in ("x","y")]
    if key in expected and key not in state and all(x in state for x in axes):
        # Old circuits had independent axes. Zero shear exactly preserves them.
        state[key] = torch.zeros_like(state[axes[0]])
        notes.append("independent-axis RoPE")


def _migrate_stem(model, state, stem_factory, migrate_stem, notes, *, tactical):
    current = model.token_stem
    stem = _prefixes(state, _STEM)
    is_cnn = "token_stem.line_kernel" in stem
    is_mlp = any(k.startswith("token_stem.ffn1.") for k in stem)
    if is_cnn == is_mlp:
        raise RuntimeError("Unrecognized or incomplete checkpoint token_stem")
    local_key = _STEM + "local_projection.weight"
    has_local = local_key in stem
    source_proj = stem.get(_STEM + "input_proj.weight")
    if source_proj is None or source_proj.ndim != 2:
        raise RuntimeError("Missing or invalid checkpoint token_stem.input_proj.weight")
    source_channels = source_proj.shape[1]
    layout_changed = source_channels != model.in_channels
    if layout_changed and not (tactical and model.in_channels == 21 and source_channels in (17,19)):
        raise RuntimeError("Unsupported checkpoint input channel layout")
    current_cnn = hasattr(current, "line_kernel")
    current_local = getattr(current,"local_projection",None) is not None
    # Check the complete source before dropping even one weight.
    with torch.device("meta"):
        declared = stem_factory(source_channels, model.hidden_size, "cnn" if is_cnn else "mlp", has_local)
    _validate_shapes(stem, {_STEM+k:_shape(v) for k,v in declared.state_dict().items()}, "Invalid checkpoint stem")

    if layout_changed:
        for name in ("input_proj.weight", "reduce.weight"):
            key = _STEM + name
            if key in stem:
                old = state[key]
                new = old.new_zeros((old.shape[0], 21))
                new[:, :source_channels-1] = old[:, :source_channels-1]
                new[:, 20] = old[:, source_channels-1]
                state[key] = new
        notes.append(f"Killer {source_channels}→21 planes")

    if migrate_stem and is_cnn and not current_cnn:
        raise ValueError("This checkpoint uses the CNN stem; resume without the legacy stem option")
    if migrate_stem and is_mlp and current_cnn:
        reference = current.state_dict()
        for key in stem:
            if not key.startswith((_STEM+"input_proj.", _STEM+"input_norm.")):
                state.pop(key)
        for key, value in reference.items():
            if _STEM+key not in state:
                state[_STEM+key] = value.detach().clone()
        notes.append("MLP→CNN stem (new directional filters initialized)")
        return current
    if migrate_stem and is_mlp and current_local and not has_local:
        state[local_key] = source_proj.new_zeros(current.local_projection.weight.shape)
        notes.append("zero-residual local stem")
        return current
    if current_cnn == is_cnn and current_local == has_local:
        return current

    # Adopt the saved topology without mutating the model until preflight passes.
    w = current.input_proj.weight
    replacement = stem_factory(model.in_channels, model.hidden_size,
                               "cnn" if is_cnn else "mlp", has_local)
    replacement = replacement.to(device=w.device, dtype=w.dtype).train(model.training)
    replacement.requires_grad_(w.requires_grad)
    notes.append("checkpoint-specific stem topology")
    return replacement


def _convert_rows(state, expected, prefix, source_count, operation, notes):
    w,b = prefix + ".weight", prefix + ".bias"
    if w not in state or state[w].ndim != 2 or state[w].shape[0] != source_count:
        return
    _validate_shapes(_prefixes(state, (prefix+".",)), {
        w: (source_count,*expected[w].shape[1:]), b: (source_count,),
    }, f"Invalid legacy {prefix}")
    state[w], state[b] = operation(state[w], state[b])
    notes.append(prefix)


def _expand_wdl(w,b):
    return (torch.cat((w*.5, torch.zeros_like(w), -w*.5)),
            torch.cat((b*.5, torch.full_like(b,-2.), -b*.5)))


def _terminal(w,b):
    return w[-1:].clone(), b[-1:].clone()


def _init(state, expected, prefixes):
    for key,value in _prefixes(expected,prefixes).items():
        if key not in state:
            state[key] = value.detach().clone()


def _main_heads(model, state, expected, notes):
    found_readout = _prefixes(state, _MAIN_QUERY + _MAIN_CELLS)
    shared = (any(key.startswith("value_readout_head.") for key in found_readout)
              and not _prefixes(state,("q_head.","q_readout_head.") + _MAIN_CELLS))
    if not found_readout:
        legacy_value = _prefixes(state, "value_head.")
        v = legacy_value.get("value_head.2.weight")
        classes = -1 if v is None or v.ndim != 2 else v.shape[0]
        if classes not in (1,3):
            raise RuntimeError("Invalid legacy pooled value checkpoint")
        h = model.hidden_size
        _validate_shapes(legacy_value,_legacy_mlp_signature("value_head.",h,h//2,classes),
                         "Invalid legacy pooled value head")
        legacy_aux = _prefixes(state,"auxiliary_head.")
        if legacy_aux:
            _validate_shapes(legacy_aux,{"auxiliary_head.weight":(2,h),"auxiliary_head.bias":(2,)},
                             "Invalid legacy pooled auxiliary head")
        other_new = tuple(p for p in _MAIN_NEW if p not in ("value_head.","auxiliary_head."))
        if _prefixes(state,other_new):
            raise RuntimeError("Mixed historical pooled and current main readout schemas")
        for key in legacy_value.keys() | legacy_aux.keys():
            del state[key]
        geometry = state.pop("value_geometry.readout.weight",None)
        if geometry is not None and (tuple(geometry.shape) not in ((1, 10), (3, 10))):
            raise RuntimeError("Invalid historical value geometry")
        _init(state, expected, _MAIN_NEW)
        notes.append("pooled→spatial main heads (new readout/auxiliary weights initialized)")
    elif shared:
        extras = tuple(k for k in state if k.startswith(("value_readout_head.","auxiliary_readout_head."))
                       and not k.startswith(tuple(p+q for p in ("value_readout_head.","auxiliary_readout_head.")
                                                  for q in ("project.","spatial."))))
        has_full_query = bool(extras)
        for p in ("value_readout_head.","auxiliary_readout_head."):
            declared = _prefixes(expected,p) if has_full_query else _prefixes(expected,(p+"project.",p+"spatial."))
            _validate_shapes(_prefixes(state,p),{k:_shape(v) for k,v in declared.items()},"Invalid shared main readout")
        _validate_shapes(_prefixes(state,"auxiliary_head."),
                         _legacy_mlp_signature("auxiliary_head.",96,64,2),"Invalid legacy shared auxiliary head")
        for key in _prefixes(expected,_MAIN_CELLS + ("q_readout_head.",)):
            src = "auxiliary_readout_head." + key.split(".",1)[1]
            if src in state:
                state[key] = state[src].clone()
        for key in _prefixes(expected,"q_head."):
            suffix = key.split(".",1)[1]
            old = state["auxiliary_head."+suffix]
            state[key] = (old[1:] if suffix.startswith("2.") else old).clone()
        for key in ("auxiliary_head.2.weight","auxiliary_head.2.bias"):
            state[key] = state[key][:1].clone()
        if not has_full_query:
            _init(state,expected,_MAIN_QUERY)
            # These branches are additive and absent in the old computation.
            for prefix in _MAIN_QUERY:
                for suffix in ("mix.2.weight","mix.2.bias"):
                    key=prefix+suffix
                    state[key] = torch.zeros_like(state[key])
        notes.append("shared→independent spatial main heads")
    _convert_rows(state,expected,"value_head.2",1,_expand_wdl,notes)
    _convert_rows(state,expected,"future_ownership_head.2",4,_terminal,notes)
    residual = "terminal_residual_head."
    if not _prefixes(state,residual):
        for key,value in _prefixes(expected,residual).items():
            state[key] = torch.zeros_like(value)
        notes.append("zero terminal residual")


def _killer_heads(model,state,expected,notes):
    prefix = "outcome_readout_head."
    source = _prefixes(state,prefix)
    if not source:
        h=model.hidden_size
        old = _prefixes(state,"outcome_head.")
        _validate_shapes(old,_legacy_mlp_signature("outcome_head.",h,64,3),
                         "Invalid legacy pooled Killer outcome head")
        for key in old:
            del state[key]
        _init(state,expected,(prefix,"outcome_head."))
        notes.append("pooled→spatial Killer outcome head (new readout weights initialized)")
    elif all(key.startswith((prefix+"project.",prefix+"spatial.")) for key in source):
        projection = _prefixes(expected,(prefix+"project.",prefix+"spatial."))
        _validate_shapes(source,{k:_shape(v) for k,v in projection.items()},"Invalid legacy Killer readout")
        _init(state,expected,prefix)
        # The new additive query head starts at exactly zero (also on hot reload).
        for key in (prefix+"decode.3.weight",prefix+"decode.3.bias"):
            state[key] = torch.zeros_like(state[key])
        notes.append("zero-residual Killer outcome query")


def load_model_checkpoint(model,state_dict,stem_factory,*,migrate_stem=False,assign=False,tactical=False):
    """Load and adapt a known, complete historical checkpoint, or fail before mutation."""
    state = _normalize(state_dict)
    expected = model.state_dict()
    if state.keys() == expected.keys() and all(_shape(v)==_shape(expected[k]) for k,v in state.items()):
        return model.load_state_dict(state,strict=True,assign=assign)

    notes = []
    stem = _migrate_stem(model,state,stem_factory,migrate_stem,notes,tactical=tactical)
    expected = OrderedDict((k,v) for k,v in expected.items() if not k.startswith(_STEM))
    expected.update((_STEM+k,v) for k,v in stem.state_dict().items())
    _migrate_rope(state,expected,notes)
    if tactical:
        _killer_heads(model,state,expected,notes)
    else:
        _main_heads(model,state,expected,notes)
    _validate_shapes(state,{k:_shape(v) for k,v in expected.items()},"Invalid checkpoint")
    if notes:
        warnings.warn(f"Historical {type(model).__name__} checkpoint migrating: {'; '.join(notes)}",
                      RuntimeWarning,stacklevel=3)
    if model.token_stem is not stem:
        model.token_stem = stem
    return model.load_state_dict(state, strict=True, assign=assign)
