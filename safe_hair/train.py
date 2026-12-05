from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import time
from contextlib import nullcontext
from typing import Dict

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Sampler

from .data.dataset import HairDataset, collate, dense_follicle_strands
from .losses import chamfer_loss, coarse_latent_loss, descriptor_loss, img_losses, rectified_flow_loss, sample_timesteps, strand_losses, validity_losses
from .render.camera import eval_cameras
from .render.portrait import synthesize_batch
from .system import EMA, SafeHair, build_system, shift_timesteps


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", action="append", help="yaml config(s); later files override earlier ones")
    ap.add_argument("overrides", nargs="*", help="dotlist overrides, e.g. train.batch_size=4")
    return ap.parse_args()


def load_cfg(config_paths, overrides=()) -> DictConfig:
    paths = config_paths or ["configs/safehair.yaml"]
    cfg = OmegaConf.load(paths[0])
    for p in paths[1:]:
        cfg = OmegaConf.merge(cfg, OmegaConf.load(p))
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    return cfg


def setup_dist():
    if "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", 1)) > 1:
        local = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local)
        dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=60))
        return dist.get_rank(), dist.get_world_size(), torch.device("cuda", local)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return 0, 1, dev


def is_dist():
    return dist.is_available() and dist.is_initialized()


def all_mean(x: torch.Tensor) -> torch.Tensor:
    if is_dist():
        x = x.clone()
        dist.all_reduce(x)
        x /= dist.get_world_size()
    return x


def cosine_lr(step, total, warmup, base_lr, min_ratio=0.02):
    if step < warmup:
        return base_lr * (step + 1) / warmup
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return base_lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * p)))


def amp_ctx(mode: str, device):
    if device.type != "cuda" or mode in ("none", "fp32", None):
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16 if mode == "bf16" else torch.float16)


class RankSampler(Sampler):
    def __init__(self, n: int, weights=None, seed: int = 0, rank: int = 0, chunk: int = 4096):
        self.n = n
        self.w = None if weights is None else torch.as_tensor(weights, dtype=torch.double)
        self.g = torch.Generator().manual_seed(seed * 1000 + rank)
        self.chunk = chunk

    def __iter__(self):
        while True:
            if self.w is None:
                idx = torch.randperm(self.n, generator=self.g)
            else:
                idx = torch.multinomial(self.w, self.chunk, replacement=True, generator=self.g)
            yield from idx.tolist()

    def __len__(self):
        return 2**31


class Objective(nn.Module):
    def __init__(self, model: SafeHair, cfg: DictConfig, stage: str):
        super().__init__()
        self.model = model
        self.cfg = cfg
        self.stage = stage
        m = model.uv_mask[None, None].float()
        self.register_buffer("latent_mask", F.max_pool2d(m, 7, 1, 3), persistent=False)

    def forward(self, batch: Dict) -> tuple:
        return self.ae(batch) if self.stage == "ae" else self.flow(batch)

    def ae(self, b):
        model, cfg, lw = self.model, self.cfg, self.cfg.loss
        occ, pts = b["occ"], b["pts"]
        R = occ.shape[1]
        raw = model.raw_field(occ, pts)
        z, mu, logvar = model.encode(raw, deterministic=False)
        K = int(cfg.train.follicle_samples)
        sub = torch.randperm(R, device=occ.device)[:K]
        pred_all = model.decode(z)
        pred = {k: (v[:, sub] if torch.is_tensor(v) and v.dim() >= 2 else v) for k, v in pred_all.items()}
        ls = strand_losses(pred, occ[:, sub], pts[:, sub], dict(lw.strand_terms))

        pos_weight = ((~occ).sum() / occ.sum().clamp_min(1)).clamp(0.2, 5.0)
        l_occ = F.binary_cross_entropy_with_logits(pred_all["occ_logit"].float(), occ.float(), pos_weight=pos_weight)
        st = lw.strand_terms
        ls["strand"] = ls["strand"] + st.occ * (l_occ - ls["occ"])
        ls["occ"] = l_occ
        lv = validity_losses(pred, model.template, occ[:, sub], dict(lw.valid_terms), model.fol_normal[sub])
        l_desc = descriptor_loss(pred["desc"], pts[:, sub], occ[:, sub])
        kl = model.encoder.kl(mu.float(), logvar.float(), model.uv_mask[None, None].float())
        total = lw.strand * ls["strand"] + lw.valid * lv["valid"] + lw.desc * l_desc + float(cfg.model.ae.kl_weight) * kl
        logs = {f"strand/{k}": v.detach() for k, v in ls.items()}
        logs.update({f"valid/{k}": v.detach() for k, v in lv.items()})
        logs.update(desc=l_desc.detach(), kl=kl.detach(), total=total.detach())
        with torch.no_grad():
            po = pred_all["occ"] > 0.5
            logs["occ_iou"] = (po & occ).sum() / ((po | occ).sum() + 1e-6)
        return total, logs

    def flow(self, b):
        model, cfg, lw = self.model, self.cfg, self.cfg.loss
        occ, pts, ren = b["occ"], b["pts"], b["ren"]
        B, R = occ.shape
        dev = occ.device
        with torch.no_grad():
            _, mu, _ = model.encode(model.raw_field(occ, pts), deterministic=True)
            z1 = model.normalize(mu.float())
        cond = model.conditioner(ren["image"], ren["cams"])
        p = float(cfg.model.flow.cfg_drop)
        if p > 0:
            drop = (torch.rand(B, device=dev) < p)
            null = model.conditioner.null_cond(B, dev, cond["cam"], cond["tokens"].shape[1])
            cond["cond"] = torch.where(drop[:, None, None, None], null["cond"], cond["cond"])
            cond["cls"] = torch.where(drop[:, None], null["cls"], cond["cls"])
            cond["tokens"] = torch.where(drop[:, None, None], null["tokens"], cond["tokens"])
        t = shift_timesteps(sample_timesteps(B, dev, str(cfg.model.flow.t_sampling)), float(cfg.model.flow.get("t_shift", 1.0)))
        p0 = float(cfg.model.flow.get("t_zero_frac", 0.0))
        if p0 > 0:
            t = torch.where(torch.rand(B, device=dev) < p0, torch.zeros_like(t), t)
        z0 = torch.randn_like(z1)
        tt = t[:, None, None, None]
        zt = (1 - tt) * z0 + tt * z1
        v = model.velocity(zt, t, cond)
        l_rf = rectified_flow_loss(v, z0, z1, self.latent_mask)
        logs = {"rf": l_rf.detach(), "vis_frac": cond["vis"].float().mean().detach()}
        z1_hat = zt + (1 - tt) * v.float()
        wc = float(lw.get("coarse", 0.0))
        if wc > 0:
            l_coarse = coarse_latent_loss(z1_hat, z1, self.latent_mask, int(lw.get("coarse_pool", 8)))
            logs["coarse"] = l_coarse.detach()
            l_rf = l_rf + wc * l_coarse
        if self.stage == "flow":
            logs["total"] = l_rf.detach()
            return l_rf, logs

        K = int(cfg.train.follicle_samples)
        sub = torch.randperm(R, device=dev)[:K]
        pred = model.decode(model.denormalize(z1_hat), sub)
        w = t.pow(float(lw.joint_t_power))
        ls = strand_losses(pred, occ[:, sub], pts[:, sub], dict(lw.strand_terms), w)
        lv = validity_losses(pred, model.template, occ[:, sub], dict(lw.valid_terms), model.fol_normal[sub], w)
        l_desc = descriptor_loss(pred["desc"], pts[:, sub], occ[:, sub], w)
        total = lw.rf * l_rf + lw.strand * ls["strand"] + lw.valid * lv["valid"] + lw.desc * l_desc
        if float(lw.get("chamfer", 0.0)) > 0:
            l_cd = chamfer_loss(pred["pts"], pts[:, sub], occ[:, sub], int(lw.get("chamfer_pts", 4096)), w)
            total = total + float(lw.chamfer) * l_cd
            logs["chamfer"] = l_cd.detach()
        if float(lw.img) > 0:
            li = img_losses(pred["pts"], pred["occ"], ren["cams"], ren["mask"], ren["orient"], ren["head_depth"], dict(lw.img_terms), density=2.0 * R / K, sample_w=w)
            total = total + lw.img * li["img"]
            logs.update({f"img/{k}": v.detach() for k, v in li.items()})
        logs.update({f"strand/{k}": v.detach() for k, v in ls.items()})
        logs.update({f"valid/{k}": v.detach() for k, v in lv.items()})
        logs.update(desc=l_desc.detach(), total=total.detach())
        return total, logs


@torch.no_grad()
def calibrate_latent(model: SafeHair, loader_iter, device, n_batches: int = 32):
    s = torch.zeros(model.latent_ch, device=device, dtype=torch.float64)
    s2 = torch.zeros_like(s)
    n = torch.zeros((), device=device, dtype=torch.float64)
    m = model.uv_mask[None, None].double()
    for _ in range(n_batches):
        b = next(loader_iter)
        occ, pts = dense_follicle_strands(b, model.decoder.fol_pos, device)
        _, mu, _ = model.encode(model.raw_field(occ, pts), deterministic=True)
        mu = mu.double()
        s += (mu * m).sum(dim=(0, 2, 3))
        s2 += (mu * mu * m).sum(dim=(0, 2, 3))
        n += m.sum() * mu.shape[0]
    if is_dist():
        for x in (s, s2, n):
            dist.all_reduce(x)
    mean = s / n
    std = (s2 / n - mean**2).clamp_min(1e-8).sqrt()
    model.latent_mean.copy_(mean.float())
    model.latent_std.copy_(std.float())
    return mean, std


class swap_ema:
    def __init__(self, model, ema):
        self.model, self.ema = model, ema

    def __enter__(self):
        if self.ema is not None:
            self.backup = {k: v.detach().clone() for k, v in self.model.state_dict().items() if k in self.ema.shadow}
            self.ema.copy_to(self.model)
        self.was_training = self.model.training
        self.model.eval()

    def __exit__(self, *a):
        if self.ema is not None:
            self.model.load_state_dict(self.backup, strict=False)
        self.model.train(self.was_training)


@torch.no_grad()
def validate(model: SafeHair, ema, val_loader, cfg, device, stage: str, max_batches: int):
    from .metrics import evaluate_asset

    rc = cfg.render
    agg: Dict[str, list] = {}
    images = None
    with swap_ema(model, ema):
        gen = torch.Generator().manual_seed(1234)
        for i, b in enumerate(val_loader):
            if i >= max_batches:
                break
            occ, pts = dense_follicle_strands(b, model.decoder.fol_pos, device)
            B = occ.shape[0]

            yaw = [0.0 if (i * B + j) % 2 == 0 else 45.0 * (1 if j % 4 < 2 else -1) for j in range(B)]
            cams = eval_cameras(rc, yaw, device=device)
            if stage == "ae":
                _, mu, _ = model.encode(model.raw_field(occ, pts), deterministic=True)
                pred = model.decode(mu)
            else:
                ren = synthesize_batch(model.template, occ, pts, rc, generator=gen, cams=cams, appearance_aug=False)
                with amp_ctx(str(cfg.train.amp), device):
                    cond = model.conditioner(ren["image"], ren["cams"])
                    zn = model.sample_latent(cond, int(cfg.infer.steps), float(cfg.infer.cfg_scale), generator=torch.Generator(device=device).manual_seed(i))

                    z0 = torch.randn(zn.shape, generator=torch.Generator(device=device).manual_seed(10_000 + i), device=device)
                    z_pm = (z0 + model.velocity(z0, torch.zeros(B, device=device), cond)).float()
                pred = model.decode(model.denormalize(zn.float()))
                pred_pm = model.decode(model.denormalize(z_pm))
                for j in range(B):
                    act = pred_pm["occ"][j] > float(cfg.infer.tau_occ)
                    if act.sum() > 0:
                        r = evaluate_asset(pred_pm["pts"][j][act].float(), b["gt"][j].to(device), model.template, cams[j], size=256, pred_occ=act, gt_occ=occ[j], max_pts=100_000)
                        for k in ("chamfer", "fscore", "iou"):
                            agg.setdefault(f"pm_{k}", []).append(r[k])
                if images is None:
                    images = ren["image"][:4].cpu()
            for j in range(B):
                act = pred["occ"][j] > float(cfg.infer.tau_occ)
                if act.sum() == 0:
                    agg.setdefault("empty_pred", []).append(1.0)
                    continue
                gt = b["gt"][j].to(device)
                r = evaluate_asset(pred["pts"][j][act].float(), gt, model.template, cams[j], size=256, pred_occ=act, gt_occ=occ[j], max_pts=100_000)
                for k, v in r.items():
                    agg.setdefault(k, []).append(v)
    out = {k: sum(v) / len(v) for k, v in agg.items()}
    out["n"] = len(agg.get("chamfer", []))
    return out, images


def save_ckpt(path, model: SafeHair, ema, opt, step, cfg, stage, extra=None):
    tmp = path + ".tmp"
    torch.save(
        dict(model=model.state_for_ckpt(), ema=ema.state_dict() if ema else None, opt=opt.state_dict(), step=step, cfg=OmegaConf.to_container(cfg, resolve=True), stage=stage, extra=extra or {}),
        tmp,
    )
    os.replace(tmp, path)


def main():
    args = parse_args()
    cfg = load_cfg(args.config, args.overrides)
    rank, world, device = setup_dist()
    stage = str(cfg.train.stage)
    assert stage in ("ae", "flow", "joint"), stage
    seed = int(cfg.train.seed)
    torch.manual_seed(seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    out_dir = str(cfg.train.out_dir)
    main_proc = rank == 0
    writer = None
    if main_proc:
        os.makedirs(out_dir, exist_ok=True)
        OmegaConf.save(cfg, os.path.join(out_dir, "config.yaml"))
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(out_dir)

    def log(*a):
        if main_proc:
            print(*a, flush=True)

    init_ck = None
    if stage in ("flow", "joint") and not cfg.train.resume:
        init = cfg.train.flow_ckpt if stage == "joint" and cfg.train.flow_ckpt else cfg.train.ae_ckpt
        assert init, "stage flow needs train.ae_ckpt; stage joint needs train.flow_ckpt"
        init_ck = torch.load(str(init), map_location="cpu", weights_only=False)

        src = OmegaConf.create(init_ck["cfg"])
        for key in ("template", "data.T", "model.latent_ch", "model.ae", "model.decoder"):
            OmegaConf.update(cfg, key, OmegaConf.select(src, key), merge=False)
        if stage == "joint":
            arch_defaults = dict(ctx_attn=False, ctx_ch=512)
            for k in ("base_ch", "ch_mult", "attn_levels", "cond_ch", "n_res_blocks", "dino", "cond_pe_freqs", "ctx_attn", "ctx_ch"):
                v = src.model.flow.get(k, arch_defaults.get(k))
                OmegaConf.update(cfg, f"model.flow.{k}", v, merge=False)
        if main_proc:
            OmegaConf.save(cfg, os.path.join(out_dir, "config.yaml"))
    model = build_system(cfg, with_flow=(stage != "ae"), device=device)
    log(model.template.describe())
    tpl = model.template
    train_ds = HairDataset(cfg.data.root, tpl, "train", mirror_aug=bool(cfg.data.mirror_aug), max_dist_factor=float(cfg.data.site_dist_factor))
    try:
        val_ds = HairDataset(cfg.data.root, tpl, "val", mirror_aug=False, max_dist_factor=float(cfg.data.site_dist_factor), return_gt=True)
    except FileNotFoundError:
        val_ds = None
    bs = int(cfg.train.batch_size)
    bp = float(cfg.data.balance_power)
    sampler = RankSampler(len(train_ds), train_ds.sample_weights(bp) if bp > 0 else None, seed, rank)
    nw = int(cfg.data.num_workers)
    train_loader = DataLoader(train_ds, batch_size=bs, sampler=sampler, num_workers=nw, collate_fn=collate, drop_last=True, pin_memory=True, persistent_workers=nw > 0, prefetch_factor=4 if nw > 0 else None)
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=2, collate_fn=collate) if (val_ds is not None and main_proc) else None
    log(f"world={world} train={len(train_ds)} val={len(val_ds) if val_ds else 0} global_batch={bs * world}")
    it = iter(train_loader)

    if stage in ("flow", "joint"):
        if init_ck is not None:
            missing, _ = model.load_ckpt_state(init_ck.get("ema") or init_ck["model"], strict=False)
            log(f"initialised from stage-{init_ck.get('stage')} checkpoint; {len(missing)} missing keys")
            del init_ck
        train_dec = stage == "joint" and bool(cfg.train.train_decoder)
        for p in model.encoder.parameters():
            p.requires_grad_(False)
        for p in model.decoder.parameters():
            p.requires_grad_(train_dec)
        if float(model.latent_std.mean()) == 1.0 and float(model.latent_mean.abs().sum()) == 0.0:
            mean, std = calibrate_latent(model, it, device)
            log(f"[latent] calibrated: |mean|~{mean.abs().mean():.3f} std~{std.mean():.3f}")
        params = [p for p in model.parameters() if p.requires_grad]
    else:
        params = list(model.encoder.parameters()) + list(model.decoder.parameters())
    log(f"stage={stage} trainable params={sum(p.numel() for p in params) / 1e6:.1f}M")

    objective = Objective(model, cfg, stage).to(device)
    if world > 1:
        objective = DDP(objective, device_ids=[device.index], find_unused_parameters=False, broadcast_buffers=False)
    bb_ids = {id(p) for p in model.conditioner.backbone.parameters()} if model.conditioner is not None else set()
    groups = [dict(params=[p for p in params if id(p) not in bb_ids], lr_mult=1.0)]
    if any(id(p) in bb_ids for p in params):
        groups.append(dict(params=[p for p in params if id(p) in bb_ids], lr_mult=float(cfg.model.flow.get("dino_lr_mult", 0.1))))
    opt = torch.optim.AdamW(groups, lr=float(cfg.train.lr), weight_decay=float(cfg.train.weight_decay), betas=(0.9, 0.99))
    ema = EMA(model, float(cfg.train.ema), skip_prefix=None if model.backbone_trained else "conditioner.backbone.") if float(cfg.train.ema) > 0 else None
    step = 0
    if cfg.train.resume:
        ck = torch.load(str(cfg.train.resume), map_location="cpu", weights_only=False)
        model.load_ckpt_state(ck["model"])
        if ema is not None and ck.get("ema"):
            ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        step = int(ck["step"])
        log(f"resumed from {cfg.train.resume} @ {step}")

    scaler = torch.amp.GradScaler(enabled=(str(cfg.train.amp) == "fp16"))
    gen = torch.Generator().manual_seed(seed * 7919 + rank * 104729 + step)
    total = int(cfg.train.iters)
    t0 = time.time()
    agg: Dict[str, float] = {}
    best = float("inf")
    objective.train()
    while step < total:
        b = next(it)
        occ, pts = dense_follicle_strands(b, model.decoder.fol_pos, device)
        batch = dict(occ=occ, pts=pts)
        if stage != "ae":
            batch["ren"] = synthesize_batch(tpl, batch["occ"], batch["pts"], cfg.render, generator=gen)
        lr = cosine_lr(step, total, int(cfg.train.warmup), float(cfg.train.lr))
        for g in opt.param_groups:
            g["lr"] = lr * g.get("lr_mult", 1.0)
        with amp_ctx(str(cfg.train.amp), device):
            loss, logs = objective(batch)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(params, float(cfg.train.grad_clip))
        if torch.isfinite(gn):
            scaler.step(opt)
        else:
            log(f"[warn] non-finite grad norm at step {step}, skipped")
        scaler.update()
        if ema is not None:
            ema.update(model)
        step += 1
        for k, v in logs.items():
            agg[k] = agg.get(k, 0.0) + float(v)
        agg["gn"] = agg.get("gn", 0.0) + float(gn)
        if step % int(cfg.train.log_every) == 0:
            n = int(cfg.train.log_every)
            vals = all_mean(torch.tensor([agg[k] / n for k in sorted(agg)], device=device))
            if main_proc:
                msg = " ".join(f"{k}={v:.4f}" for k, v in zip(sorted(agg), vals.tolist()))
                el = (time.time() - t0) / n
                eta = el * (total - step) / 3600
                print(f"[{stage} {step}/{total}] lr={lr:.2e} {msg} ({el * 1000:.0f}ms/it, eta {eta:.1f}h)", flush=True)
                for k, v in zip(sorted(agg), vals.tolist()):
                    writer.add_scalar(f"{stage}/{k}", v, step)
                writer.add_scalar("lr", lr, step)
            agg = {}
            t0 = time.time()
        if main_proc and (step % int(cfg.train.ckpt_every) == 0 or step == total):
            save_ckpt(os.path.join(out_dir, "last.pt"), model, ema, opt, step, cfg, stage)
            if step % (int(cfg.train.ckpt_every) * 10) == 0:
                save_ckpt(os.path.join(out_dir, f"step_{step:07d}.pt"), model, ema, opt, step, cfg, stage)
        if main_proc and val_loader is not None and (step % int(cfg.train.val_every) == 0 or step == total):
            tv = time.time()
            res, images = validate(model, ema, val_loader, cfg, device, stage, int(cfg.train.val_batches))
            print(f"[val {stage} {step}] " + " ".join(f"{k}={v:.4f}" for k, v in res.items()) + f" ({time.time() - tv:.0f}s)", flush=True)
            for k, v in res.items():
                writer.add_scalar(f"val_{stage}/{k}", v, step)
            if images is not None:
                writer.add_images(f"val_{stage}/input", images, step)
            with open(os.path.join(out_dir, "val.jsonl"), "a") as f:
                f.write(json.dumps(dict(step=step, **res)) + "\n")
            if res.get("chamfer", float("inf")) < best:
                best = res["chamfer"]
                save_ckpt(os.path.join(out_dir, "best.pt"), model, ema, opt, step, cfg, stage, extra=dict(val=res))
            t0 = time.time()
    if main_proc:
        save_ckpt(os.path.join(out_dir, "last.pt"), model, ema, opt, step, cfg, stage)
        print("done", flush=True)
    if is_dist():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
