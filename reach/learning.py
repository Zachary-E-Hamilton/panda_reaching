"""Behavioral cloning and a least-squares baseline, using the same observations."""

import numpy as np

from .rollout import rollout


def normalizer(x):
    return x.mean(0).astype(np.float32), np.maximum(x.std(0), 1e-3).astype(np.float32)


def fit_linear(x, y, mask_velocity=False):
    mean, scale = normalizer(x)
    z = (x - mean) / scale
    if mask_velocity:
        z[:, 7:14] = 0

    coef = np.linalg.lstsq(
        np.column_stack((z, np.ones(len(z)))), y, rcond=1e-7
    )[0]
    return {
        "mean": mean,
        "scale": scale,
        "w0": coef[:-1].astype(np.float32),
        "b0": coef[-1].astype(np.float32),
        "layers": np.int64(1),
        "mask_velocity": np.int64(mask_velocity),
    }


def policy_from(weights):
    mean, scale = weights["mean"], weights["scale"]
    layers = [(weights[f"w{i}"], weights[f"b{i}"]) for i in range(int(weights["layers"]))]
    mask_velocity = bool(weights.get("mask_velocity", False))

    def action(x):
        z = (np.asarray(x, dtype=np.float32) - mean) / scale
        if mask_velocity:
            z[..., 7:14] = 0
        for i, (w, b) in enumerate(layers):
            z = z @ w + b
            if i + 1 < len(layers):
                z = np.maximum(z, 0)
        return z

    return action


def saveable(net, mean, scale):
    from torch import nn

    w = {"mean": mean, "scale": scale, "layers": np.int64(3)}
    for i, layer in enumerate(layer for layer in net if isinstance(layer, nn.Linear)):
        w[f"w{i}"] = layer.weight.detach().numpy().T.copy()
        w[f"b{i}"] = layer.bias.detach().numpy().copy()
    return w


def fit_mlp(x, y, xv, yv, env, val_cases, seed, epochs, check_every, velocity_mode="raw"):
    import torch
    from torch import nn

    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 1000)
    augment_rng = torch.Generator().manual_seed(seed + 2000)
    mean, scale = normalizer(x)
    train_x, train_y = torch.from_numpy((x - mean) / scale), torch.from_numpy(y)
    val_x, val_y = torch.from_numpy((xv - mean) / scale), torch.from_numpy(yv)

    # Match the expert's inputs.
    if velocity_mode == "mask":
        train_x[:, 7:14] = 0
        val_x[:, 7:14] = 0

    net = nn.Sequential(
        nn.Linear(17, 128), nn.ReLU(),
        nn.Linear(128, 128), nn.ReLU(),
        nn.Linear(128, 7),
    )
    lr = 0.001
    batch_size = 512
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    best, best_score, history = None, None, []
    bad_checks = 0
    for epoch in range(1, epochs + 1):
        net.train()
        total = 0.0
        v_perm = (
            torch.randperm(len(train_x), generator=augment_rng)
            if velocity_mode == "shuffle" else None
        )
        for ids in torch.randperm(len(train_x), generator=rng).split(batch_size):
            features = train_x[ids]
            if v_perm is not None:
                # The expert ignores joint speeds.
                features[:, 7:14] = train_x[v_perm[ids], 7:14]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(net(features), train_y[ids])
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(ids)
        if epoch % check_every and epoch != epochs:
            continue

        net.eval()
        with torch.inference_mode():
            mse = float(loss_fn(net(val_x), val_y))
        weights = saveable(net, mean, scale)
        if velocity_mode == "mask":
            weights["mask_velocity"] = np.int64(1)

        policy = policy_from(weights)
        runs = [rollout(env, case, policy) for case in val_cases]
        success = sum(run.outcome == "success" for run in runs)
        error = float(np.mean([run.errors[-1] for run in runs]))
        history.append({
            "epoch": epoch,
            "train_mse": total / len(train_x),
            "val_mse": mse,
            "val_successes": success,
            "val_trials": len(runs),
            "val_error_m": error,
        })

        # Rank by success, then distance, then loss.
        score = (-success, error, mse)
        if best_score is None or score < best_score:
            best_score, best, best_epoch = score, weights, epoch
            bad_checks = 0
        else:
            bad_checks += 1
            if bad_checks >= 2:
                break
    return best, best_epoch, history
