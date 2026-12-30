"""Episode-batched adapters for offline PushT video. No reward or state inputs."""
from __future__ import annotations

import numpy as np
import torch

from mqr.jepa.intact_history import (OnlineVisualHistory, write_error_frame,
                                     read_error_frame)
from mqr.jepa.visual_motion import IDX, VARIANTS, MotionInputs, OnlineMotion, basis, solve_ridge

TARGET = [6, 8, 10]
BATCH_EPISODES = 4
WARMUP = 16


def groups(ids: np.ndarray) -> list[np.ndarray]:
    """Form consecutive complete groups of four support episodes."""
    if not (np.array_equal(np.unique(ids), np.arange(80)) and (np.diff(ids) >= 0).all()):
        raise ValueError("Expected support episodes 0..79 in order")
    return [np.flatnonzero((ids >= i) & (ids < i+BATCH_EPISODES)) for i in range(0, 80, BATCH_EPISODES)]


def features(data: dict, ix, predictor: bool, negative: str | None = None) -> tuple:
    """Return prefix-only features and causally indexed model predictions."""
    z = data["z"][ix, :6].astype(np.float64)
    if predictor:
        step = data["one_step"][ix].astype(np.float64)
        forecast = data[negative or "context"][ix].astype(np.float64)
    else:
        step = z[:, :-1]
        forecast = np.broadcast_to(z[:, -1:], step.shape).copy()
    u = data[(negative+"_raw") if negative else "raw"][ix].reshape(-1,10,5,2).sum(2)
    return z, step, forecast, u


def _history_input(values: tuple, device: str, multi: bool) -> list[torch.Tensor]:
    tensors = [torch.as_tensor(x, device=device, dtype=torch.float64) for x in values[:3]]
    if multi:
        tensors.append(torch.as_tensor(values[-1]/5, device=device, dtype=torch.float64))
    return tensors


def history(support: dict, held: dict, predictor: bool, multi: bool, device: str) -> tuple[dict,dict]:
    """Train one original short residual memory. Score only after freeze."""
    model = OnlineVisualHistory(device=device, multi_axis=multi)
    traces = []
    for ix in groups(support["starts"][:,0]):
        batch = features(support, ix, predictor)
        pred = model.predict(*_history_input(batch, device, multi))
        actual = torch.as_tensor(support["z"][ix][:,TARGET], device=device, dtype=torch.float64)
        traces.append(dict(before=model.count, windows=len(ix),
                           mse=(pred["ring"]-actual).square().mean((0,2)).cpu().tolist()))
        model.observe(actual)
    model.freeze()
    beta = model.coefficients().cpu().numpy()
    result = {}
    label = ("jepa_" if predictor else "image_")+("axes_" if multi else "single_")
    for neg in (None, "wrong", "zero"):
        values = features(held, slice(None), predictor, neg)
        out = model.predict(*_history_input(values, device, multi))
        for k,v in out.items():
            if not neg or k == "ring":
                result[label+k+("_"+neg if neg else "")] = v.cpu().numpy()
    return result, {"updates":traces, "coefficients":beta.tolist(), "order":list(model.fits)}


def past_directions(past: np.ndarray, step: np.ndarray, commands: np.ndarray,
                    axes: np.ndarray, device: str) -> dict[str,np.ndarray]:
    """Project the earlier four real innovations only after ordered writing."""
    errors = past[:, 1:]-step
    early = torch.as_tensor(errors[:, :4], device=device, dtype=torch.float64)
    u = torch.as_tensor(commands/5, device=device, dtype=torch.float64)
    last = errors[:, -1]@axes
    out = {"recent":np.repeat(last[:,None], 3, axis=1)}
    for name in ("ring","swap","sum","last","free","misaligned"):
        frame = write_error_frame(early, u[:,:4], name)
        direction = read_error_frame(frame,early,u[:,5:]).transpose(0,1).cpu().numpy()
        out[name] = direction@axes
    return out


def motion(support: dict, held: dict, predictor: bool, device: str) -> tuple[dict,dict]:
    """Learn a rotation per command axis and a prequential three-scalar readout."""
    batches = groups(support["starts"][:,0])
    warm = np.concatenate(batches[:WARMUP//BATCH_EPISODES])
    latent = support["z"][warm, :6]
    center, axes = basis(latent.reshape(-1,latent.shape[-1]))
    model = OnlineMotion(center, axes, use_predictor=predictor)
    names = (*VARIANTS, "no_motion")
    gram = np.zeros((len(names),3,3,3))
    rhs = np.zeros((len(names),3,3,1))
    log = []
    designs = []

    def forecast(data, ix, neg=None):
        past, step, pred, commands = features(data, ix, predictor, neg)
        z = past[:, -1]
        predictions = model.predict(MotionInputs(z, commands[:, 5:], pred if predictor else None))
        move = np.stack([predictions[name]-z[:,None] for name in VARIANTS] + [np.zeros_like(predictions["ring"])])
        f = np.stack((np.broadcast_to((z-center)[:,None], move.shape), move,
                      np.broadcast_to((z-step[:, -1])[:,None], move.shape)), -1)
        gains = solve_ridge(gram, rhs)[..., 0]
        fitted = np.einsum("abhdj,ahj->abhd", f, gains)+center
        result = {"raw_"+k:p for k,p in predictions.items()}
        result.update(zip(names, fitted))
        result["masked"] = fitted[0]-move[0]*gains[0,None,:,None,1]
        net = commands[:, 5:].cumsum(1)[:, IDX]
        latent = np.broadcast_to(z[:,None], predictions["ring"].shape)
        x = (z-center)@axes
        parts = [latent, pred[:, IDX]-latent, net] if predictor else [latent, net]
        rows = {"base":np.concatenate(parts, -1),
                "quadratic":(net[..., None]*x[:, None, None]).reshape(len(x), 3, -1)}
        for k,v in predictions.items():
            rows[k] = (v-latent)@axes
        if predictor:
            extra = past_directions(past,step,commands,axes,device)
            rows["past_recent"] = np.concatenate((rows["ring"],extra.pop("recent")), -1)
            for k,v in extra.items():
                rows["past_"+k] = np.concatenate((rows["past_recent"],v), -1)
        return f, result, rows

    # The first sixteen episodes set the fixed basis. No readout labels are
    # taken from their predictions. In the first call every response is identity.
    for batch_ix,ix in enumerate([warm, *batches[WARMUP//BATCH_EPISODES:]]):
        f, predictions, design = forecast(support, ix)
        designs.append(design)
        actual = support["z"][ix,6:].astype(np.float64)
        y = actual[:,IDX]-center
        log.append(dict(before=model.count, windows=len(ix), readout_update=bool(batch_ix),
                        raw_mse=np.square(predictions["raw_ring"]-actual[:,IDX]).mean((0,2)).tolist()))
        model.observe(actual)
        if batch_ix:
            gram += np.einsum("abhdj,abhdk->ahjk", f, f)
            rhs[...,0] += np.einsum("abhdj,bhd->ahj", f, y)
    model.freeze()
    label = "motion_" if predictor else "plain_"
    outputs = {}
    rows = {k:np.concatenate([d[k] for d in designs]) for k in designs[0]}
    fit = {}
    for k in rows:
        full = rows[k] if k == "base" else np.concatenate((rows["base"], rows[k]), -1)
        x = full.transpose(1,0,2)
        y = support["z"][:,TARGET].astype(float).transpose(1,0,2)
        x0, y0 = x.mean(1,keepdims=True), y.mean(1,keepdims=True)
        dx = x-x0
        w = solve_ridge(dx.transpose(0,2,1)@dx, dx.transpose(0,2,1)@(y-y0))
        fit[k] = x0, y0, w
    for neg in (None, "wrong", "zero"):
        _, out, design = forecast(held, slice(None), neg)
        for k,v in out.items():
            if not neg or k in ("ring", "raw_ring", "free_midpoint"):
                outputs[label+k+("_"+neg if neg else "")] = v
        for k,(x0,y0,w) in fit.items():
            if neg and k not in ("base", "ring", "past_ring"):
                continue
            test_x = design[k] if k == "base" else np.concatenate((design["base"],design[k]), -1)
            pred = y0+(test_x.transpose(1,0,2)-x0)@w
            outputs[label+"wide_"+k+("_"+neg if neg else "")] = pred.transpose(1,0,2)
            if k == "ring" and not neg:
                outputs[label+"wide_masked"] = (pred-design[k].transpose(1,0,2)@w[:,-model.k:]).transpose(1,0,2)
    weights = model.coefficients()["ring"]
    a,b = weights[:2*model.k].reshape(2,model.k,model.k)
    return outputs, dict(updates=log, readout=solve_ridge(gram,rhs)[...,0].tolist(), order=names,
                         rotation_weights=weights.tolist(), max_skew_error=float(np.max(
                             np.abs(np.stack([a+a.T,b+b.T])))),
                         generator_commutator_norm=float(np.linalg.norm(a@b-b@a)),
                         wide_scalars={k:int(v[2].size+v[1].size) for k,v in fit.items()},
                         active_scalars=2*model.k*(model.k-1)//2 +
                         (2+int(predictor)*model.k)*model.k+9,
                         basis_scalars=int(axes.size+center.size))


def paired_regression(x: np.ndarray, y: np.ndarray, test: np.ndarray) -> np.ndarray:
    """Support-only multi-output ridge, centering on training means."""
    x0 = x.mean(0)
    y0 = y.mean(0)
    x = x-x0
    return (test-x0) @ solve_ridge(x.T@x, x.T@(y-y0)) + y0


def baselines(train: dict, held: dict) -> dict[str,np.ndarray]:
    """Direct and mean-reversion controls using completed support only."""
    start, z = (d["z"][:, 5].astype(float) for d in (train,held))
    target = train["z"][:, TARGET].astype(float)
    mean = start.mean(0)
    result = {name:held[name][:,IDX].astype(float) for name in ("context", "cold", "zero", "wrong")}
    result["hold"] = np.broadcast_to(z[:, None], result["context"].shape)
    result["mean"] = np.broadcast_to(mean, result["context"].shape)
    scale = np.einsum("bd,bhd->h", start-mean, target-mean)/np.square(start-mean).sum()
    result["shrink"] = mean + (z-mean)[:, None]*scale[None,:,None]
    v = z-held["z"][:,4]
    result["velocity"] = z[:,None]+v[:,None]*np.asarray([1,3,5])[None,:,None]
    for mode in ("command", "image_command", "image_only", "image_jepa_command", "jepa_delta"):
        rows = []
        for t,idx in enumerate(IDX):
            def design(d):
                u = d["raw"][:,25:25+5*(idx+1)].sum(1)
                x = d["z"][:,5].astype(float)
                p = d["context"][:,idx]-x
                if mode == "command":
                    return u
                if mode == "image_command":
                    return np.column_stack((x,u))
                if mode == "image_only":
                    return x
                if mode == "jepa_delta":
                    return p
                return np.column_stack((x,p,u))
            # State here refers only to the initial visual embedding.
            use_anchor = mode in ("command","jepa_delta")
            y = target[:,t]-start if use_anchor else target[:,t]
            rows.append(paired_regression(design(train), y, design(held))+(z if use_anchor else 0.))
        result[mode] = np.stack(rows, 1)
    return result


def proposals(train: dict, held: dict, device: str) -> tuple[dict,dict]:
    """Ensure that no image after the prediction time enters held-out inference."""
    required = ("z", "raw", "starts", "context", "one_step", "cold", "zero", "wrong")
    source = {k:train[k] for k in required}
    obs = {k:held[k] for k in (*required, "wrong_raw", "zero_raw")}
    obs["z"] = obs["z"][:, :6].copy()
    result = baselines(source, obs)
    fits = {}
    for enabled in (True, False):
        label = "jepa" if enabled else "image"
        for multi in (True, False):
            data, fit = history(source, obs, enabled, multi, device)
            fits[label+("_axes" if multi else "_single")] = fit
            result.update(data)
        data, fit = motion(source, obs, enabled, device)
        fits[label+"_motion"] = fit
        result.update(data)
    for got,expected in (("motion_wide_base","image_jepa_command"),("plain_wide_base","image_command")):
        if not np.allclose(result[got], result[expected], atol=1e-9, rtol=1e-9):
            raise ValueError("Direct support-only regression mismatch")
    if not all(np.isfinite(v).all() and v.shape == result["hold"].shape for v in result.values()):
        raise ValueError("Malformed proposal")
    return result, fits
