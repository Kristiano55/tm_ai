"""
IQN learner for the Trackmania AI, modelled on Linesight (the TMNF AI that beat world records).

  * Implicit Quantile Network (distributional Q-learning), dueling head, 21 steering levels x gas/coast/brake.
  * Replay buffer: every experience is learned from many times (iqn_reuse), so rare great laps are not wasted.
  * n-step returns (3) and "mini-races": the AI maximises progress over the next `minirace_s` seconds.
    The time left in the mini-race is an input; each sample gets a random one, as in Linesight.
  * Exploration: epsilon-greedy + Boltzmann, decaying over training.
  * Champion tests run in their own process on a copy of the weights: training never pauses for them.

Started by tm_ai.py when the "algo" setting is "iqn".
"""
import copy
import json
import math
import multiprocessing as mp
import os
import shutil
import time
from collections import OrderedDict
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import config as cfgmod
import gpuinfo
import npq
import search
import tm_ai as T
from guard import CollapseGuard, FlatWatch
from npq import attach as _attach

N_STEP = 3            # steps per learning sample; set_nstep() reads iqn_nstep in every process that builds samples


def set_nstep(cfg):
    """iqn_nstep (all IQN runs, read at every start): the replay is rebuilt each start, so it can change on resume."""
    global N_STEP
    N_STEP = int(cfg.get("iqn_nstep", 3))


def set_batch(cfg):
    """iqn_batch (all IQN runs, read at every start by the learner): samples per update. Reuse counts samples, so half the
    batch = up to twice as many updates (if the GPU keeps up), each with about the same step size."""
    global BATCH
    BATCH = int(cfg.get("iqn_batch", 512))


EMB = 64
N_Q, K_Q = 8, 32          # quantiles per sample for the loss / for choosing actions
KAPPA = 5e-3
BATCH = 512
PER_ALPHA, PER_EPS, PER_REFRESH = 0.6, 1e-3, 10      # prioritized replay (Schaul et al.)
PER_BETA = [(0, 0.4), (3e6, 1.0)]                    # importance-sampling correction, annealed to 1 with the LR schedule
NORM_EVERY = 10                                      # learner updates between input-statistics updates
WARMUP = int(os.environ.get("TMAI_IQN_WARMUP", 20000))   # experiences before learning starts


def sched(points, x):
    """Piecewise-linear schedule over env steps."""
    xs, ys = zip(*points)
    return float(np.interp(x, xs, ys))


LR = [(0, 1e-3), (3e6, 5e-5), (15e6, 1e-5)]
# Linesight learner (iqn_learner "linesight", new runs): LR held at 5e-5 until 12M, log-linear between the points
# (Linesight from_exponential_schedule); RAdam, weight decay lr/50 per update, target self-loss clamp ratio 4
def ls_points(hold_m=12):
    """Linesight LR points: 5e-5 from 3M until hold_m million steps, then 3M steps down to 1e-5 (iqn_lr_hold_m)."""
    h = float(hold_m) * 1e6
    return [(0, 1e-3), (3e6, 5e-5), (h, 5e-5), (h + 3e6, 1e-5)]


LR_LS = ls_points(12)       # = [(0, 1e-3), (3e6, 5e-5), (12e6, 5e-5), (15e6, 1e-5)]
WD_RATIO, SL_CLAMP = 1 / 50, 4.0


def sched_exp(points, x):
    """Exponential (log-linear) schedule over env steps, constant outside the points (Linesight)."""
    xs, ys = zip(*points)
    return float(math.exp(np.interp(x, xs, np.log(ys))))


def lr_at(learner, steps, hold_m=12):
    """Learning rate of the schedule this run's learner uses (hold_m: iqn_lr_hold_m, Linesight learner only)."""
    return sched_exp(ls_points(hold_m), steps) if learner == "linesight" else sched(LR, steps)


def lr_hold(cfg, ctr):
    """Million steps at which the LR starts to fall: iqn_lr_hold_m, sooner when the run went flat (ctr[4], guard.FlatWatch)."""
    return min(float(cfg.get("iqn_lr_hold_m", 12)), (ctr[4] or 1e12) / 1e6)


BOLTZ = [(0, 0.15), (3e6, 0.03)]
GAMMA = [(0, 0.999), (2.5e6, 1.0)]
MR_GROW = (3e6, 6e6)    # iqn_minirace_end_s: the mini-race grows from minirace_s to the run's mr_end over these steps


def per_map(cfg, steps):
    """Steps as the schedules count them (LR, random actions, PER beta, gamma): per map in a new AI for every map. All
    maps together used up the early phase (3M steps) after 0.43M steps on each of 7 maps, one map alone gets all of it.
    shortcut: the number of maps at the run's first start (iqn.json sched_x), maps added later don't stretch it."""
    return steps / cfg.get("_sched_x", 1)


def mr_len(cfg, steps):
    """(H, H_max): mini-race length now and at its longest, in steps. Runs with mr_end (iqn.json, horizon "minirace")
    grow linearly from minirace_s to mr_end seconds over MR_GROW; others: fixed H = H_max."""
    st = lambda sec: max(N_STEP + 1, int(round(sec * 100 / cfg["ticks_per_step"])))
    s0, e = float(cfg["minirace_s"]), float(cfg.get("_iqn_mr_end") or 0.0)
    if e <= 0 or cfg.get("_iqn_horizon") != "minirace":
        return st(s0), st(s0)
    f = min(max((per_map(cfg, steps) - MR_GROW[0]) / (MR_GROW[1] - MR_GROW[0]), 0.0), 1.0)
    return st(s0 + (e - s0) * f), st(e)


def act_frac(cfg, steps):
    """Time left the car acts with (fraction of H_max): H(steps) / H_max (1.0 without mr_end)."""
    h, hm = mr_len(cfg, steps)
    return h / hm


def gamma_at(cfg, steps):
    """Discount per step: the GAMMA ramp, capped at iqn_gamma_max (0.999: never 1, see CLAUDE.md IQN notes). With the
    Linesight horizon ("minirace": nothing after the mini-race counts) the ramp reaches 1 like Linesight's."""
    if cfg.get("_iqn_horizon") == "minirace":
        return sched(GAMMA, per_map(cfg, steps))
    return min(sched(GAMMA, per_map(cfg, steps)), float(cfg.get("iqn_gamma_max", 0.999)))


OS_LONG, OS_MAX = 40, 5      # Linesight oversample_long_term_steps / oversample_maximum_term_steps


def sample_tau(H, b, linesight=False):
    """Steps left in each sample's mini-race (1..H). Uniform for older runs; Linesight: elapsed =
    clip(|randint(-40 + 5, H + 5)| - 5, 0), which oversamples a (nearly) full mini-race ahead, the case the car acts in."""
    if not linesight:
        return np.random.randint(1, H + 1, b)
    el = np.clip(np.abs(np.random.randint(-OS_LONG + OS_MAX, H + OS_MAX, b)) - OS_MAX, 0, H - 1)
    return H - el


def cut_steps(w, cut):
    """Steps of an n-step window w [(obs, action, reward, greedy), ...] to use: with `cut` (Linesight's
    discard_non_greedy_actions_in_nsteps) the return stops before the first random / Boltzmann action after the
    sample's own step, and bootstraps from that state instead."""
    if cut:
        for j in range(1, len(w)):
            if not w[j][3]:
                return j
    return len(w)


def end_code(info):
    """Replay end code of a finished episode: 0 = goes on (lap limit / car restarted: NOT terminal, bootstrapped),
    1 = finished, 2 = failed (stuck / no progress / off-zone: the time cost for the rest of the mini-race)."""
    if info.get("TimeLimit.truncated", False):
        return 0
    return 1 if info.get("finished") else 2


def nstep_target(r, k, end, c, tau, gamma, H, horizon="bootstrap", ex=0.0, fx=1.0, vpace=None):
    """n-step return part of the IQN target (numpy, per sample). r [B, N_STEP] rewards, k real steps, end codes,
    c time cost per step, tau steps left in the sample's mini-race. horizon "bootstrap": a mini-race ending inside
    the k steps (tau <= k, end 0) takes its full k steps and bootstraps with a FULL mini-race left. horizon
    "minirace" (Linesight): the end of the mini-race is terminal, the return stops there, no bootstrap. Returns R,
    bootstrap mask, the bootstrap discount gamma^k, and the time left at the bootstrap state.
    Adaptive rewards (minirace only, rewards.Adapt): ex = steps the car's last pace keeps paying after the end of the
    mini-race (exit speed), fx = crash cost factor, vpace = pay per step at the sample's own speed."""
    if horizon == "minirace":
        m = np.minimum(k, tau)
        disc = gamma ** np.arange(r.shape[1])
        R = (r * disc * (np.arange(r.shape[1])[None, :] < m[:, None])).sum(1)
        boot = (end == 0) & (tau > k)
        if ex or fx != 1.0:
            fail = (end == 2) & (k <= tau)
            # pace of the last step, never above what the speed allows (a paid-out skipped stretch), never below standing
            # still = what a crash gets; a finish cuts its last step short: the speed before it counts
            last = np.where((end == 1) & (k <= tau), vpace, np.minimum(r[np.arange(len(r)), m - 1], 1.1 * vpace + 0.1 * c))
            R = R + ex * gamma ** m * np.where(boot | fail, 0.0, np.maximum(last, -c))
            R = R - np.where(fail, fx * c * (tau - m + ex), 0.0)
        else:
            R = R - np.where(end == 2, c * np.maximum(tau - m, 0), 0.0)
        return R, boot, gamma ** k * boot, np.maximum(tau - k, 0)
    trunc = (end == 0) & (tau <= k)
    m = np.where(trunc, k, np.minimum(k, tau))
    disc = gamma ** np.arange(r.shape[1])
    mask = np.arange(r.shape[1])[None, :] < m[:, None]
    R = (r * disc * mask).sum(1)
    R = R - np.where(end == 2, c * np.maximum(tau - m, 0), 0.0)   # a failed race keeps paying the time cost
    boot = end == 0
    left2 = np.where(trunc, H, np.maximum(tau - k, 0))
    return R, boot, gamma ** k * boot, left2
def boot_z(net, tgt, x2, ret_tau=False):
    """Target quantiles [B, N_Q] at the bootstrap states: the ONLINE net picks the action (its own random taus), the
    target net values it with fresh taus (double DQN). Before, the target net picked AND valued with the same 8 taus,
    so the max over noisy estimates kept pushing values up; with 84 actions (iqn2_actions "analog") caelid_5's mean
    value went 19 -> 346 in 30 min (value loss 16 -> 141) while it drove at ~0.1 progress/step."""
    b = x2.shape[0]
    a2 = net.prefer(x2, torch.rand(b, N_Q, device=x2.device)).argmax(1)
    tau2 = torch.rand(b, N_Q, device=x2.device)
    zt = tgt.taken(x2, tau2, a2)
    return (zt, tau2) if ret_tau else zt


def quantile_loss(tgt_z, z, taus):
    """Per-sample IQN quantile Huber loss: tgt_z [B, Nt] targets, z [B, N] outputs at taus [B, N]. Also returns td."""
    td = tgt_z[:, None, :] - z[:, :, None]
    hub = torch.where(td.abs() <= KAPPA, 0.5 * td ** 2 / KAPPA, td.abs() - 0.5 * KAPPA)
    return ((taus[:, :, None] - (td.detach() < 0).float()).abs() * hub).sum(1).mean(1), td


def self_loss_clamp(tgt_z, tau2, sl):
    """Linesight's target self-loss clamp (iqn.py train_on_batch): per-sample factor typical_clamped / correction,
    where self loss = sqrt(quantile loss of the target against itself) measures how spread the target is.
    sl: device tensor [typical, typical_clamped] (EMA 0.99, updated in place). Terminal samples (all target quantiles
    equal) have self loss 0 and get the floor typical / 4 like in Linesight."""
    s, _ = quantile_loss(tgt_z, tgt_z, tau2)
    s = s.sqrt()
    sl[0] = 0.99 * sl[0] + 0.01 * s.mean()
    corr = s.clamp(min=sl[0] / SL_CLAMP)
    sl[1] = 0.99 * sl[1] + 0.01 * corr.mean()
    return sl[1] / corr


CLEAR_CLIP = 0.1          # iqn_clear: a worse action is pushed down by at most this much x iqn_clear
TAU_B = 0.01


def grid_taus(k, lo=0.0, dev=None):
    """[1, k]: the k fixed midpoints of [lo, 1]."""
    return (lo + (1.0 - lo) * (torch.arange(k, device=dev, dtype=torch.float32) + 0.5) / k).unsqueeze(0)


class IQNNet(nn.Module):
    """Classic IQN (dueling, flat advantage head) with the defaults. head "factored": the advantage of action
    k = steer * modes + mode is A_steer(steer) + A_mode(mode) + A_joint(k) on the shared hidden layer (A_joint's last
    layer starts at 0), so every step teaches its steering level and its throttle mode.
    canon (perm, sign, cols) = one bend instead of two: a moment whose road ahead (sum of the inputs `cols`) goes to the
    -x side is seen flipped left-right (x[perm] * sign) and its steering flipped back: what it learns in one direction counts in both."""

    def __init__(self, n_in, n_act, hid=256, head="flat", modes=4, canon=None):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(n_in, hid), nn.LeakyReLU(), nn.Linear(hid, hid), nn.LeakyReLU())
        self.phi = nn.Linear(EMB, hid)
        self.adv = nn.Sequential(nn.Linear(hid, hid), nn.LeakyReLU(), nn.Linear(hid, n_act))
        self.val = nn.Sequential(nn.Linear(hid, hid), nn.LeakyReLU(), nn.Linear(hid, 1))
        self.register_buffer("ipi", torch.arange(1, EMB + 1, dtype=torch.float32) * math.pi)
        from ppo_ext import ObsNorm
        self.norm = ObsNorm(n_in)                     # running input mean/std (pass-through until the first update)
        self.head, self.nm, self.canon = head, int(modes), canon is not None
        if canon:                                     # not saved: they follow from the inputs
            k = np.arange(n_act)
            for name, v in zip(("c_perm", "c_sign", "c_cols", "c_act"), (*canon, n_act - modes - k + 2 * (k % modes))):
                self.register_buffer(name, torch.as_tensor(v), persistent=False)
        if head == "factored":                        # steering + throttle advantages shared across the actions
            self.ns = n_act // self.nm
            assert self.ns * self.nm == n_act, (n_act, self.nm)
            self.adv_s, self.adv_m = nn.Linear(hid, self.ns), nn.Linear(hid, self.nm)
            nn.init.zeros_(self.adv[2].weight)        # the per-action part starts at 0: it only learns what the
            nn.init.zeros_(self.adv[2].bias)          # steering + throttle sum can't express

    def advantage(self, ha):
        """A(k) from the hidden layer. Factored: A_steer + A_mode + A_joint (see the class doc)."""
        a = self.adv[2](ha)
        if self.head == "factored":
            a = a + self.adv_s(ha).repeat_interleave(self.nm, dim=1) + self.adv_m(ha).repeat(1, self.ns)
        return a

    def flipped(self, x):
        """canon: the rows whose road ahead goes to the -x side."""
        return x[:, self.c_cols].sum(1) < 0

    def flip_back(self, a, x):
        """a [B, .., A] of the moments as the network saw them -> of the real ones."""
        return torch.where(self.flipped(x).view(-1, *[1] * (a.dim() - 1)), a[..., self.c_act], a) if self.canon else a

    def norm_part(self, x):
        """The inputs as the network sees them, also for the running normaliser."""
        return torch.where(self.flipped(x)[:, None], x[:, self.c_perm] * self.c_sign, x) if self.canon else x

    def feat(self, x):
        return self.body(self.norm(self.norm_part(x)))

    def mix(self, x, taus):
        """[B * N, hid]: the features at every outcome level. taus [B, N], or [1, N] = the same levels for every row."""
        e = F.leaky_relu(self.phi(torch.cos(taus.unsqueeze(-1) * self.ipi)))
        return (self.feat(x).unsqueeze(1) * e).reshape(len(x) * taus.shape[1], -1)

    def forward(self, x, taus):                       # x [B, n_in], taus [B, N] -> quantiles [B, N, A]
        z = self.mix(x, taus)
        a, v = self.advantage(self.adv[1](self.adv[0](z))), self.val(z)
        return self.flip_back((v + a - a.mean(1, keepdim=True)).view(len(x), taus.shape[1], -1), x)

    def taken(self, x, taus, ac, gap=False):
        """forward(x, taus) at the action ac[i] of row i only -> [B, N]: same numbers, without the outputs of the others.
        gap: also [B, 1], how much worse that action is than the best one of its row (<= 0, no gradient)."""
        z = self.mix(x, taus)
        if self.canon:
            ac = torch.where(self.flipped(x), self.c_act[ac], ac)
        ha = self.adv[1](self.adv[0](z)).view(len(x), taus.shape[1], -1)
        w = b = 0.0
        for lin, k in ([(self.adv[2], ac)] if self.head != "factored" else
                       [(self.adv[2], ac), (self.adv_s, ac // self.nm), (self.adv_m, ac % self.nm)]):
            w = w + lin.weight[k] - lin.weight.mean(0)
            b = b + lin.bias[k] - lin.bias.mean()
        out = self.val(z).view(len(x), -1) + torch.bmm(ha, w.unsqueeze(2)).squeeze(2) + b.unsqueeze(1)
        if not gap:
            return out
        with torch.no_grad():
            a = self.advantage(ha.mean(1))                     # the last layers are linear: mean first
            return out, a.gather(1, ac[:, None]) - a.amax(1, keepdim=True)

    def prefer(self, x, taus):
        """forward(x, taus).mean(1) minus a number per row (the state's value): the same best action and gaps, half the work."""
        ha = self.adv[1](self.adv[0](self.mix(x, taus)))
        return self.flip_back(self.advantage(ha.view(len(x), taus.shape[1], -1).mean(1)), x)     # the last layers are linear: mean first

    def q(self, x, k=K_Q, lo=0.0, grid=False):
        """Mean over k random quantiles; lo > 0 = only the upper part of the outcome range (taus in [lo, 1]):
        the action whose good outcomes are best (risk-seeking, used on risk laps). grid=True: the k fixed
        midpoints of [lo, 1] instead (same for every row, no randomness: cheaper and repeatable for driving)."""
        if grid:
            return self(x, grid_taus(k, lo, x.device)).mean(1)
        return self(x, lo + (1.0 - lo) * torch.rand(x.shape[0], k, device=x.device)).mean(1)


class IQN2Net(IQNNet):
    """IQN v2: the depth camera (2 channels: distance, surface; cam_h x cam_w) goes through a small CNN, the float
    inputs (+ time left, the last column) through the normaliser; both meet in a 512-wide body, then the same
    dueling IQN heads. Input layout = TMEnv iqn2 obs + time left: [floats n_float][cam dist][cam surface][tau]."""

    def __init__(self, n_in, n_act, cam, n_float, hid=512, head="flat", modes=4):
        super().__init__(n_float + 1, n_act, hid, head=head, modes=modes)
        self.cw, self.ch = int(cam[0]), int(cam[1])
        self.nf, self.nc = int(n_float), self.cw * self.ch
        assert n_in == self.nf + 2 * self.nc + 1, (n_in, self.nf, self.nc)
        self.conv = nn.Sequential(nn.Conv2d(2, 16, 3, 1, 1), nn.LeakyReLU(), nn.Conv2d(16, 32, 3, 2, 1), nn.LeakyReLU(),
                                  nn.Conv2d(32, 64, 3, 2, 1), nn.LeakyReLU(), nn.Flatten())
        with torch.no_grad():
            nconv = self.conv(torch.zeros(1, 2, self.ch, self.cw)).shape[1]
        self.body = nn.Sequential(nn.Linear(self.nf + 1 + nconv, hid), nn.LeakyReLU(), nn.Linear(hid, hid),
                                  nn.LeakyReLU())

    def norm_part(self, x):
        return torch.cat([x[:, :self.nf], x[:, -1:]], 1)

    def feat(self, x):
        img = x[:, self.nf:self.nf + 2 * self.nc].reshape(len(x), 2, self.ch, self.cw)
        return self.body(torch.cat([self.norm(self.norm_part(x)), self.conv(img)], 1))


def make_net(spec, n_in, n_act):
    """The run's network: IQN2Net for spec {"arch": "iqn2", "cam": [w, h], "n_float": n}, IQNNet(hid, head, modes) for
    {"arch": "mlp", "hid": H, "head": "flat" | "factored", "modes": M[, "canon": [recall, surf2, grip]]}, else the classic
    IQNNet (256, flat)."""
    if spec and spec.get("arch") == "iqn2":
        return IQN2Net(n_in, n_act, spec["cam"], spec["n_float"], head=spec.get("head", "flat"),
                       modes=spec.get("modes", 4))
    if spec and spec.get("arch") == "mlp":           # IQN v1 (new runs: 512 wide, shared head; see layout_cfg)
        canon = None
        if spec.get("canon"):                        # [recall, surf_more, grip] of its inputs; + the time-left input
            perm, sign = T.mirror_inputs(*spec["canon"])
            canon = np.append(perm, n_in - 1), np.append(sign, 1.0).astype(np.float32), T.TMEnv.path_x(15)     # 150 m ahead
        return IQNNet(n_in, n_act, hid=int(spec.get("hid", 256)), head=spec.get("head", "flat"),
                      modes=int(spec.get("modes", 4)), canon=canon)
    return IQNNet(n_in, n_act)


class Replay:
    def __init__(self, cap, dim):
        self.cap, self.i, self.n = cap, 0, 0
        self.o = np.zeros((cap, dim), np.float16)
        self.o2 = np.zeros((cap, dim), np.float16)
        self.a = np.zeros(cap, np.int64)
        self.r = np.zeros((cap, N_STEP), np.float32)
        self.k = np.zeros(cap, np.int64)            # real steps in this sample (<= N_STEP)
        self.end = np.zeros(cap, np.int8)           # 0 = goes on, 1 = finished, 2 = failed (stuck/off-zone)
        self.c = np.zeros(cap, np.float32)          # time cost per step (charged for the rest of a failed race)
        self.p = np.zeros(cap, np.float32)          # PER priority (already ^alpha); new samples get the max so far
        self.pm = np.ones(1, np.float32)

    def add(self, o, a, rs, k, o2, end, c):
        j = self.i
        self.o[j], self.a[j], self.o2[j], self.k[j], self.end[j], self.c[j] = o, a, o2, k, end, c
        self.r[j] = 0.0
        self.r[j, :k] = rs
        self.p[j] = self.pm[0]
        self.i, self.n = (j + 1) % self.cap, min(self.n + 1, self.cap)

    def sample_raw(self, b, idx=None):
        """Like sample(), but the observations stay float16 (the learner converts them on the device)."""
        if idx is None:
            idx = np.random.randint(0, self.n, b)
        return self.o[idx], self.a[idx], self.r[idx], self.k[idx], self.o2[idx], self.end[idx], self.c[idx]

    def sample(self, b, idx=None):
        o, a, r, k, o2, end, c = self.sample_raw(b, idx)
        return o.astype(np.float32), a, r, k, o2.astype(np.float32), end, c


NM = [3]              # throttle modes of this IQN run (4 with iqn_gas_brake); set by layout_cfg()


def act_index(k):
    return np.array([k // NM[0], k % NM[0]])


def layout_cfg(cfg, run_dir, quiet=False):
    """Steering levels + throttle modes of this IQN run. IQN checkpoints don't convert, so an existing run keeps its
    saved layout (iqn.json; older ones: 21 levels x 3 modes) and iqn_steer_levels / iqn_gas_brake apply to new runs."""
    want = (int(cfg.get("iqn_steer_levels", 21)), 4 if cfg.get("iqn_gas_brake") else 3)
    if cfg.get("algo") == "iqn2":                     # IQN v2: Linesight's 12 keyboard actions, or 21 levels x 4
        want = (3, 4) if cfg.get("iqn2_actions", "keys12") == "keys12" else (21, 4)
    meta = T.read_json(Path(run_dir) / "iqn.json")
    have = None
    if cfg.get("resume", True) and meta.get("n_act") and ((Path(run_dir) / "latest.pt").exists()
                                                            or (Path(run_dir) / "latest.prev.pt").exists()
                                                            or (Path(run_dir) / "champion.pt").exists()):
        have = (int(meta["levels"]), int(meta["modes"])) if meta.get("levels") else (21, 3)
    lv, nm = have or want
    if have and have != want and not quiet:
        T.say(f"IQN: this run keeps its layout ({lv} steering levels, {nm} throttle modes); the IQN steering levels / "
              "gas+brake settings only apply to new IQN runs (IQN checkpoints can't be converted).")
    NM[0] = nm
    net = meta.get("net") or {}
    if have and net.get("arch") == "iqn2":            # an IQN v2 run keeps its camera (checkpoints don't convert)
        cam = (int(net["cam"][0]), int(net["cam"][1]), float(net.get("fov", cfg.get("cam_fov", 120.0))))
        if cam != (cfg.get("cam_w"), cfg.get("cam_h"), cfg.get("cam_fov")) and not quiet:
            T.say(f"IQN v2: this run keeps its camera ({cam[0]} x {cam[1]}, {cam[2]:g} deg); camera settings only "
                  "apply to new IQN v2 runs.")
        cfg = dict(cfg, cam_w=cam[0], cam_h=cam[1], cam_fov=cam[2])
    head = net.get("head", "flat") if have else cfg.get("iqn2_head", "factored")   # existing runs keep their head
    # IQN v1 network: new runs 512 wide with the shared head ("wide", default) or the classic 256 ("classic");
    # existing runs keep theirs (iqn.json net, older runs: None = classic)
    if have:
        v1_net = net if net.get("arch") == "mlp" else None
    else:
        v1_net = ({"arch": "mlp", "hid": 512, "head": "factored", "modes": nm}
                  if cfg.get("iqn_net", "wide") == "wide" else None)
    cfg = dict(cfg, _iqn_head=head, _iqn_net=v1_net)
    per, greedy = bool(cfg.get("iqn_per", True)), float(cfg.get("iqn_greedy_share", 0.2))
    # Linesight learning rules (new runs): mini-race end terminal, n-step cut at random actions, time-left
    # oversampling, exploitation laps from the spawn
    hz = cfg.get("iqn_horizon", "minirace")
    lin = dict(horizon=hz if hz in ("minirace", "bootstrap") else "minirace", cut=True, tleft="linesight",
               spawn_greedy=True)
    if have:                                          # an existing run keeps its replay sampling (older runs: uniform)
        per = bool(meta.get("per", False))           # ... and its lap mix (older runs: no greedy laps)
        greedy = float(meta.get("greedy", 0.0))
        lin = dict(horizon=meta.get("horizon", "bootstrap"), cut=bool(meta.get("cut", False)),
                   tleft=meta.get("tleft", "uniform"), spawn_greedy=bool(meta.get("spawn_greedy", False)))
    # ghost inputs (IQN v1): new runs do not see the ghost (Linesight-style); existing runs keep theirs
    # (iqn.json "ghost_in"; missing = on). Rewards, cuts, VCPs and starts still use the ghost.
    if cfg.get("algo") == "iqn":
        ghost_in = bool(meta.get("ghost_in", True)) if have else bool(cfg.get("iqn_ghost_inputs", False))
    else:
        ghost_in = True
    # recall inputs (IQN v1 only): fixed per run; new runs take the setting, existing runs keep iqn.json's (missing = off)
    recall = bool(meta.get("recall", False)) if have else bool(cfg.get("recall", False))
    recall = recall and cfg.get("algo") == "iqn"
    # second material page (IQN v1 only): same rule, setting surf_more (default on), iqn.json "surf_more" (missing = off)
    surf2 = bool(meta.get("surf_more", False)) if have else bool(cfg.get("surf_more", True))
    surf2 = surf2 and cfg.get("algo") == "iqn"
    # grip inputs (IQN v1 only): same rule, setting grip_inputs (default on), iqn.json "grip" (missing = off)
    grip = bool(meta.get("grip", False)) if have else bool(cfg.get("grip_inputs", True))
    grip = grip and cfg.get("algo") == "iqn"
    # one AI for every map: new runs see every bend from the same side (IQNNet canon); older ones learn half mirrored
    if not have and v1_net and cfg.get("algo") == "iqn" and cfg.get("run_type") == "base" and cfg.get("iqn_mirror", True):
        cfg["_iqn_net"] = dict(v1_net, canon=[recall, surf2, grip])
    # growing mini-race (horizon "minirace" only): new runs take iqn_minirace_end_s, existing runs iqn.json's (missing = 0)
    mr_end = float(meta.get("mr_end", 0.0)) if have else float(cfg.get("iqn_minirace_end_s", 8.0))
    mr_end = mr_end if lin["horizon"] == "minirace" else 0.0
    # learner (optimizer, weight decay, self-loss clamp, LR schedule): new runs take iqn_learner, existing runs keep
    # iqn.json's (missing = "classic", the learner they were trained with)
    learner = meta.get("learner", "classic") if have else cfg.get("iqn_learner", "linesight")
    learner = learner if learner in ("linesight", "classic") else "classic"
    # search while training (IQN v1): new runs get iqn.json "search"; runs from before (missing) never search
    srch = bool(meta.get("search", False)) if have else cfg.get("algo") == "iqn"
    srch = srch and cfg.get("algo") == "iqn"
    # early phase per map (per_map): new runs for every map; runs from before (missing) keep counting all maps together
    sx = int(meta.get("sched_x", 1)) if have else (
        max(1, len(cfg.get("map_pool") or [])) if cfg.get("run_type") == "base" and cfg.get("algo") == "iqn" else 1)
    n_s = min(int(cfg.get("iqn_search_cars", 2)), int(cfg.get("envs", 1)) - 1) if srch else 0
    return dict(cfg, _iqn_search_on=srch, _iqn_search=max(n_s, 0), _iqn_levels=lv, _iqn_modes=nm, _iqn_per=per, _iqn_greedy=greedy, _iqn_horizon=lin["horizon"],
                _iqn_cut=lin["cut"], _iqn_tleft=lin["tleft"], _iqn_spawn_greedy=lin["spawn_greedy"],
                _ghost_in=ghost_in, _recall=recall, _surf2=surf2, _grip=grip, _iqn_mr_end=mr_end, _iqn_learner=learner,
                _sched_x=sx)


def algo_conflict(cfg, run_dir):
    """IQN and IQN v2 networks don't convert: a run folder with a model keeps the algorithm it was trained with.
    Returns the reason to refuse, or None."""
    rd = Path(run_dir)
    if not any((rd / f).exists() for f in ("latest.pt", "latest.prev.pt", "champion.pt", "latest.zip", "champion.zip")):
        return None
    v2 = (T.read_json(rd / "iqn.json").get("net") or {}).get("arch") == "iqn2"
    if cfg.get("algo") == "iqn2" and not v2:
        return (f"Run '{rd.name}' was trained with {'PPO' if (rd / 'latest.zip').exists() or (rd / 'champion.zip').exists() else 'IQN'}: "
                "IQN v2 needs a NEW run (new run name). Nothing was changed.")
    if cfg.get("algo") == "iqn" and v2:
        return f"Run '{rd.name}' is an IQN v2 run: set the algorithm to IQN v2 or use a new run name. Nothing was changed."
    return None


WARM_STEPS = 3_000_000    # a run started from another run's network begins here in the schedules (LR, random actions)


def warm_from_iqn(cfg, run_dir):
    """New IQN v1 run with iqn_warm_run naming an IQN run: start from that run's champion network (weights + input
    statistics) and its iqn.json (layout + learning rules). It is saved as this run's latest.pt, so the normal resume
    does the rest: fresh optimizer, replay refill, LR 5e-5 and few random actions from the first step (LR 1e-3 and
    random driving would wipe out what it knows). A PPO run in iqn_warm_run keeps its old meaning. Returns cfg."""
    run_dir, name = Path(run_dir), cfg.get("iqn_warm_run", "")
    if cfg.get("algo") != "iqn" or not name or (cfgmod.has_model(run_dir) and cfg.get("resume", True)):
        return cfg
    many = cfg.get("run_type") == "base"                      # a new list of maps starts from another all-maps AI
    ai = cfgmod.base_dir(name) if cfgmod.has_model(cfgmod.base_dir(name)) else None
    if many and (ai is None or ai == run_dir):                # a map run's name (or its own) means nothing here: from zero
        return cfg
    src = ai if many else cfgmod.find_run(name) or ai
    if src is not None and (src / "champion.zip").exists():
        return cfg
    pt = next((src / f for f in ("champion.pt", "latest.pt") if (src / f).exists()), None) if src is not None else None
    meta = T.read_json(src / "iqn.json") if pt else {}
    why = (f"there is no trained run '{name}'" if not meta else
           f"'{src.name}' is an IQN v2 run, its network doesn't fit" if (meta.get("net") or {}).get("arch") == "iqn2" else
           f"'{run_dir.name}' already has a trained network, use a new run name" if cfgmod.has_model(run_dir) else "")
    if why:
        raise SystemExit(f"Can't start from another run (setting 'Start from run'): {why}. Nothing was changed.")
    sd = torch.load(pt, map_location="cpu")
    sd = sd if pt.name == "champion.pt" else sd.get("ema") or sd["net"]
    if "norm.var" in sd:
        # inputs that never changed on the old map (surfaces it doesn't have) kept their random start weights: neutral
        sd["body.0.weight"][:, sd["norm.var"] < 1e-6] = 0.0
        sd["norm.count"].clamp_(max=1.6e6)                # input statistics: half the new map's after ~15 min (~1,800 samples/s)
    freeze_iqn_rewards(cfg, run_dir)                      # while the run is still new: after this it has a model
    T.write_json(run_dir / "iqn.json", dict(meta, warm=src.name, search=True, sched_x=1))   # search: like every new run
    T.atomic_save(run_dir / "latest.pt", lambda p: torch.save(
        {"net": sd, "tgt": sd, "steps": WARM_STEPS, "learner": meta.get("learner", "classic")}, p))
    T.say(f"New run '{run_dir.name}' starts from the network of '{src.name}' ({pt.name}), with its steering levels and "
          f"learning rules. Its step count starts at {WARM_STEPS:,}, so it learns gently from the start.")
    return dict(cfg, resume=True)


def iqn2_rules(cfg):
    """IQN v2 keeps the target still: no section fallback, no own-line switching, no laps cut behind the ghost."""
    return dict(cfg, sec_fallback=False, own_line_s=0.0, cut_behind_s=0.0)


def freeze_iqn2_rewards(run_dir):
    """A new IQN v2 run freezes the minimal rewards (progress, time, checkpoint, finish, give-up cost) in its
    rewards.json: no ghost, no wall-hit penalty, no legacy terms; Settings changes never move them. Existing
    rewards.json files are kept."""
    f = Path(run_dir) / "rewards.json"
    if f.exists():
        return
    w = {k: 0.0 for k in cfgmod.ALL_TERMS}
    w.update({k: float(v[0]) for k, v in cfgmod.WEIGHTS.items()})
    w.update(ghost_weight=0.0, w_hit=0.0)
    T.write_json(f, {"preset": "iqn2", "weights": w, "t": time.time()})


REPLAY_HEADROOM_GB = 1.0   # RAM kept free for the learner, the tester and Windows (the cars are already running)
REPLAY_FLOOR = 300000      # never shrunk below this (the old default; caelid_11 collapsed on a shrunk 100k replay)


def n_frames(cap):
    """Observations a SharedReplay of cap experiences has room for: one each + 5 % for lap / search try ends
    (fake training with search: 3-4 %)."""
    return cap + cap // 20 + 64


def replay_bytes(cap, dim, bits=()):
    """RAM of a SharedReplay: its observations (float16, on/off inputs 1 bit) + where the two of an experience are, action,
    rewards, steps, end, cost, priority."""
    nb = sum(b - a for a, b in bits)
    return n_frames(int(cap)) * (2 * (dim - nb) + (nb + 7) // 8) + int(cap) * (4 + 4 + 2 + 4 * N_STEP + 1 + 1 + 4 + 4)


def bit_cols(cfg):
    """Input columns that are only ever 0 or 1: the surface one-hots of page 1 (material, gameplay, rays) and page 2."""
    E = T.TMEnv
    a, b = E.DIFF_COL + 1, E.N_BASE + (T.N_RECALL if cfg.get("_recall") else 0)
    return ((a, E.N_BASE - E.N_ICE),) + (((b, b + T.N_SURF2),) if cfg.get("_surf2") else ())


class BitObs:
    """float16 observations [cap, dim] of which the columns `bits` ((start, stop), ...) are stored as single bits."""
    TAB = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).astype(np.float16).view("V16").ravel()  # byte -> 8 inputs

    def __init__(self, f, b, dim, bits):
        self.f, self.b, self.shape = f, b, (len(f), dim)
        edge = [0] + [x for ab in bits for x in ab] + [dim]
        self.parts, nf, nb = [], 0, 0                         # (is bit, columns, columns in f / unpacked b)
        for j, (x, y) in enumerate(zip(edge, edge[1:])):
            at = nb if j % 2 else nf
            self.parts.append((j % 2, slice(x, y), slice(at, at + y - x)))
            nb, nf = (nb + y - x, nf) if j % 2 else (nb, nf + y - x)

    def __setitem__(self, j, o):
        o = np.asarray(o)
        for bit, x, y in self.parts:
            if not bit:
                self.f[j, y] = o[x]
        self.b[j] = np.packbits(np.concatenate([o[x] for bit, x, _ in self.parts if bit]) > 0.5)

    def take(self, idx, out):
        f, b = self.f[idx], self.TAB[self.b[idx]].view(np.float16).reshape(len(idx), -1)
        for bit, x, y in self.parts:
            out[:, x] = b[:, y] if bit else f[:, y]
        return out

    def __getitem__(self, idx):
        return self.take(idx, np.empty((len(idx), self.shape[1]), np.float16))


class Seen:
    """The first (or second) observation of each experience: x[idx] = frames[at[idx]]."""

    def __init__(self, frames, at, dim):
        self.frames, self.at, self.shape = frames, at, (len(at), dim)

    def take(self, idx, out):
        f, at = self.frames, self.at[idx]
        return f.take(at, out) if isinstance(f, BitObs) else np.take(f, at, axis=0, out=out)

    def __getitem__(self, idx):
        return self.take(idx, np.empty((len(idx), self.shape[1]), np.float16))


def replay_fit(cap, dim, avail=None, bits=()):
    """Replay size that fits the free RAM (keeps REPLAY_HEADROOM_GB free); logs the size and the RAM it takes. A too
    big replay on Windows ends in error 1455 (paging file too small), so it is shrunk with a message instead."""
    if avail is None:
        try:
            import psutil
            avail = psutil.virtual_memory().available
        except Exception:
            avail = None
    per = replay_bytes(100000, dim, bits) / 1e5
    if avail is not None:
        room = max(0.0, avail - REPLAY_HEADROOM_GB * 1e9)
        if cap * per > room:
            new = max(min(cap, REPLAY_FLOOR), int(room // per) // 10000 * 10000)
            if new < cap:
                T.say(f"IQN: replay memory {cap:,} needs ~{cap * per / 1e9:.1f} GB but only {avail / 1e9:.1f} GB "
                      f"of RAM is free; using {new:,} experiences (~{new * per / 1e9:.1f} GB). For the full size close "
                      f"other programs (browser, game) or use one car fewer.")
                cap = new
    T.say(f"IQN: replay memory {cap:,} experiences (~{cap * per / 1e9:.1f} GB of RAM)")
    return cap


PER_BLOCK = 64


def per_table(p):
    """Prioritized replay: running sum of the priorities per block of 64 rows. Adding up all rows one by one took 11 ms
    at 2M rows, this 0.5 ms."""
    m = len(p) // PER_BLOCK * PER_BLOCK
    s = np.einsum("ij->i", p[:m].reshape(-1, PER_BLOCK)).astype(np.float64)
    return np.cumsum(np.append(s, p[m:].sum(dtype=np.float64)) if m < len(p) else s)


def per_sample(p, cum, b, beta, rng):
    """b rows with P(i) = p_i / sum p (stratified: first the block from per_table, then the row in it) and their
    importance-sampling weights (n P(i))^-beta / max. The table may be a few updates old; a row emptied since then
    (priority 0) gets weight 0."""
    tot = cum[-1]
    u = (np.arange(b) + rng.rand(b)) * (tot / b)
    k = np.minimum(np.searchsorted(cum, u, side="right"), len(cum) - 1)
    lo = np.where(k > 0, cum[k - 1], 0.0)
    rows = np.minimum(k[:, None] * PER_BLOCK + np.arange(PER_BLOCK), len(p) - 1)
    c = np.where(rows == k[:, None] * PER_BLOCK + np.arange(PER_BLOCK), p[rows], 0.0).cumsum(1, dtype=np.float64)
    at = np.minimum((u - lo) / np.maximum(cum[k] - lo, 1e-300), 1.0 - 1e-9) * c[:, -1]
    idx = rows[np.arange(b), np.minimum((c <= at[:, None]).sum(1), PER_BLOCK - 1)]
    pi = p[idx] / np.maximum(c[:, -1], 1e-300) * (cum[k] - lo) / tot         # the chance each of these rows really had
    w = np.where(pi > 0, np.maximum(pi, 1e-300) * len(p), np.inf) ** (-beta)
    return idx, (w / max(w.max(), 1e-300)).astype(np.float32)


def ema_init(ema, net, sd=None):
    """Smoothed driver weights: start from a saved EMA state dict when there is one, else from net."""
    if sd is not None:
        try:
            load_net(ema, sd)
            return True
        except Exception as e:
            T.say(f"IQN: saved smoothed weights not usable ({str(e)[:60]}); starting them from the network")
    ema.load_state_dict(net.state_dict())
    return False


def ema_pairs(ema, net):
    """Floating-point parameters of (ema, net), in matching order, for ema_update."""
    pe, pn = [], []
    for a, b in zip(ema.parameters(), net.parameters()):
        if a.is_floating_point():
            pe.append(a)
            pn.append(b)
    return pe, pn


def ema_update(pairs, d):
    """ema = d * ema + (1 - d) * net for the parameters (buffers are copied at publish time, see ema_sync)."""
    with torch.no_grad():
        torch._foreach_mul_(pairs[0], d)
        torch._foreach_add_(pairs[0], pairs[1], alpha=1.0 - d)


def ema_sync(ema, net):
    """Buffers (input normalisation statistics etc.) are copied from net, not averaged."""
    with torch.no_grad():
        for a, b in zip(ema.buffers(), net.buffers()):
            a.copy_(b)


def load_net(net, sd):
    """load_state_dict that accepts checkpoints from before the input normaliser (identity stats, PRIOR count)."""
    from ppo_ext import norm_keys_missing
    sd, old = norm_keys_missing(net, sd, "norm.")
    net.load_state_dict(sd)
    return old


def with_tau(obs, tau_frac):
    return np.concatenate([obs, np.full((len(obs), 1), tau_frac, np.float32)], axis=1).astype(np.float32)


GAS_P = {3: (0.7, 0.2, 0.1), 4: (0.7, 0.15, 0.1, 0.05)}   # random actions: mostly gas (uniform = brake 1/3)


def random_action(n_act, rng):
    """Random exploration action: any steering level, throttle mostly gas. A uniform pick held brake a third of the
    time (half with gas+brake) and fresh runs crawled into "stuck" at the start."""
    nm = NM[0]
    m = int(rng.choice(nm, p=GAS_P.get(nm, None)))
    return int(rng.integers(n_act // nm)) * nm + m


RISK_LO = 0.5     # risk laps act on the upper half of the predicted outcomes (taus 0.5..1)
ACT_GRID = 8      # driving picks: 8 fixed outcome levels (iqn_act_taus "grid8"); "random32" = old 32 random


def act_tau_mode(cfg):
    """Outcome levels used to pick actions: "grid8" (default) or "random32" (the old 32 random levels)."""
    return "random32" if cfg.get("iqn_act_taus", "grid8") == "random32" else "grid8"


def _act_q(net, x, lo, tau_mode):
    """[B, actions]: which action is better and by how much, not what the state is worth (that costs as much again)."""
    if tau_mode == "random32":
        return net.q(x, lo=lo)
    return net.prefer(x, grid_taus(ACT_GRID, lo, x.device))


BURST_MAX_EPS = 0.2  # line bursts start once exploration is down to this (early runs: plain random gas-heavy actions)


class Bursts:
    """Line bursts (iqn_burst): per car, a 0.3-1 s run of steps steering a constant offset away from the argmax
    (temporally correlated exploration, so a different line through a corner gets tried). share = part of the
    random-action budget spent on bursts."""
    LEN = (6, 20)

    def __init__(self, n_env, rng, share):
        self.rng, self.share = rng, float(share)
        self.left, self.off, self.mode = [0] * n_env, [0] * n_env, [-1] * n_env   # mode -1 = argmax's throttle

    def end(self, i):
        self.left[i] = 0

    def start(self, i, levels):
        r = self.rng
        self.left[i] = int(r.integers(self.LEN[0], self.LEN[1] + 1))
        self.off[i] = int(r.choice((-1, 1))) * int(r.integers(2, max(3, levels // 5) + 1))
        nm = NM[0]
        self.mode[i] = int(r.choice(nm, p=GAS_P.get(nm, None))) if r.random() < 0.2 else -1

    def step(self, i, best):
        """Burst action for car i around argmax index best (decrements its steps left)."""
        nm = NM[0]
        levels = self.n_act // nm
        s, m = divmod(int(best), nm)
        self.left[i] -= 1
        return int(np.clip(s + self.off[i], 0, levels - 1)) * nm + (m if self.mode[i] < 0 else self.mode[i])


class Slides:
    """Slide tries (iqn_slide_starts): this share of the practice starts begins with what drives a drift or a speedslide:
    strong steering held with gas+brake or the brake for 0.2-1 s, then gas with the same steering. Single random 50 ms
    inputs never get there. Only right at a practice start, where the ghost's state can be inside a slide: measured on
    Drifting 2026-12-23, 4 % of such tries beat the network there, 0.3 % from its own driving. The rewards decide.
    A start in the air (Loops, a jump right before its hard turn: 2 tries in 437 starts) waits up to 2 s for the landing."""
    MIN_V = 0.28                                              # obs speed / 100 m/s (~100 km/h; a lap from the spawn: 0)
    AIR = 40                                                  # decisions to wait for a wheel on the ground

    def __init__(self, n_env, rng, share):
        self.rng, self.share = rng, float(share)
        self.new, self.todo, self.tried = [True] * n_env, [[] for _ in range(n_env)], [False] * n_env
        self.wait = [0] * n_env                               # decisions left in which this lap's try can start

    def end(self, i, skip=False):
        """Car i's lap is over: the next observation is a start. skip: no try there (TMEnv.no_slide: it would throw away
        the record's state; 0 of 7 kept Super Reactors' trick)."""
        self.new[i], self.todo[i], self.tried[i], self.wait[i] = not skip, [], False, 0

    def plan(self, best, n_act):
        """One try as a list of actions. It mostly steers to the side the network wants to go."""
        r, nm = self.rng, NM[0]
        mid = n_act // nm // 2
        side = np.sign(int(best) // nm - mid) if r.random() < 0.75 else 0
        steer = mid + int(side or r.choice((-1, 1))) * (mid if r.random() < 0.7 else int(r.integers(mid // 2, mid + 1)))
        hold = int(r.choice((nm - 1, 2, 0), p=(0.6, 0.2, 0.2)))        # gas+brake (3 modes: brake), brake, gas
        return [steer * nm + hold] * int(r.integers(4, 21)) + [steer * nm] * int(r.integers(0, 11))

    def act(self, i, o, best, n_act):
        """Car i's action of a running (or just started) try, None = drive normally."""
        if self.new[i]:
            self.new[i] = False
            self.wait[i] = self.AIR if o[0] > self.MIN_V and self.rng.random() < self.share else 0
        if self.wait[i]:
            self.wait[i] -= 1
            if any(o[10:14]):                                 # (bouncing after a landing: rarely 3 wheels)
                self.wait[i], self.todo[i], self.tried[i] = 0, self.plan(best, n_act), True
        return self.todo[i].pop(0) if self.todo[i] else None


def _gap(qi):
    """best minus 2nd-best action value of one row (small = the choice barely matters)."""
    t = np.partition(np.asarray(qi, np.float64), -2)[-2:]
    return float(t[1] - t[0])


def choose(net, obs, eps, beps, rng, seed_noise=None, greedy=None, rnd=None, risk=None, ng=None, tau_mode="random32",
           gaps=None, tau_frac=1.0, bursts=None, rows=None, slides=None, q=None):
    """obs [B, dim] -> action indices; full mini-race ahead when acting. greedy[i] = pure argmax for row i (an
    exploitation lap: no epsilon, no Boltzmann). risk[i] = row i is on a risk lap: it picks by the upper half of the
    predicted outcomes (still with epsilon / Boltzmann). rnd (list) gets True per row whose action was not the
    argmax pick. ng (list) gets True per row whose action differs from the argmax (n-step cut). tau_mode: see
    act_tau_mode (pass the run's mode from cfg). gaps (list) gets, per row that took the argmax (greedy or no random
    / Boltzmann pick), the value gap between the best and 2nd-best action (fragility gauge; view only). bursts (Bursts) +
    rows (car id per row): line bursts on non-greedy, non-risk rows; None = off. slides (Slides): its held tries at
    practice starts; None = off. q (list): the action values a car worked out itself (npq.py), None = this network's (risk
    rows always)."""
    with torch.no_grad():
        ri = [i for i in range(len(obs)) if risk is not None and risk[i]]
        if q is None:
            x = torch.from_numpy(with_tau(obs, tau_frac))
            q = _act_q(net, x, 0.0, tau_mode).numpy()
            if ri:
                q[ri] = _act_q(net, x[ri], RISK_LO, tau_mode).numpy()
        else:
            q = list(q)
            for lo, js in ((0.0, [i for i in range(len(obs)) if q[i] is None and i not in ri]), (RISK_LO, ri)):
                if js:
                    for i, v in zip(js, _act_q(net, torch.from_numpy(with_tau(obs[js], tau_frac)), lo, tau_mode).numpy()):
                        q[i] = v
            q = np.stack(q)
    out = q.argmax(1)
    best = out.copy()
    for i in range(len(out)):
        if greedy is not None and greedy[i]:
            if rnd is not None:
                rnd.append(False)
            if ng is not None:
                ng.append(False)
            if gaps is not None:
                gaps.append(_gap(q[i]))
            continue
        k = slides.act(rows[i], obs[i], best[i], q.shape[1]) if slides is not None else None
        if k is not None:
            out[i] = k
            if rnd is not None:
                rnd.append(True)
            if ng is not None:
                ng.append(bool(k != best[i]))
            continue
        if bursts is not None and bursts.share > 0 and eps <= BURST_MAX_EPS and not (risk is not None and risk[i]):
            car = rows[i] if rows is not None else i
            bursts.n_act = q.shape[1]
            levels = q.shape[1] // NM[0]
            if bursts.left[car] <= 0 and bursts.rng.random() < eps * bursts.share / (sum(Bursts.LEN) / 2):
                bursts.start(car, levels)
            if bursts.left[car] > 0:
                out[i] = bursts.step(car, best[i])
                if rnd is not None:
                    rnd.append(True)
                if ng is not None:
                    ng.append(True)
                continue
            e = eps * (1.0 - bursts.share)
        else:
            e = eps
        u = rng.random()
        if u < e:
            out[i] = random_action(q.shape[1], rng)
        elif u < e + beps:
            out[i] = int(np.argmax(q[i] + TAU_B * rng.gumbel(size=q.shape[1])))
        if rnd is not None:
            rnd.append(u < e + beps)
        if gaps is not None and u >= e + beps:
            gaps.append(_gap(q[i]))
        if ng is not None:
            ng.append(bool(out[i] != best[i]))
    return out


def run_lap(env, net, cfg, sd=None, steps=1e12):
    """One lap without learning: the best action every time, or (sd) a repeatable try with 2 % random ones."""
    rng = np.random.default_rng(sd)
    torch.manual_seed(0 if sd is None else sd)            # IQN quantiles can be sampled: reproducible tries
    obs, _ = env.reset()
    done, info = False, {}
    while not done:
        a = choose(net, obs[None], 0.0 if sd is None else 0.02, 0.0, rng, tau_mode=act_tau_mode(cfg),
                   tau_frac=act_frac(cfg, steps))[0]
        obs, _, term, trunc, info = env.step(act_index(a))
        done = term or trunc
    return info


def load_driver(cfg, run_dir):
    """(cfg with the run's input layout, the network its cars drive with, its step count) from latest.pt."""
    cfg, meta = layout_cfg(cfg, run_dir, quiet=True), T.read_json(Path(run_dir) / "iqn.json")
    net = make_net(meta.get("net"), meta["n_in"], meta["n_act"])
    d = torch.load(Path(run_dir) / "latest.pt", map_location="cpu")
    load_net(net, d.get("ema") or d["net"])
    return cfg, net, int(d.get("steps", 0))


# --- champion tests in their own process -----------------------------------------------------------
def test_worker(cfg, run_dir, n_in, n_act, inbox, busy, tstat=None, maps=None, opened=None):
    """maps (one AI for many maps): [(cfg, map folder, slug), ...] tested in turn, one map per test, each with its own
    champion, line and ghost in its folder; no rollback (one network for all of them)."""
    NM[0] = int(cfg.get("_iqn_modes") or 3)
    torch.set_num_threads(1)
    T.raise_priority()
    run_dir = Path(run_dir)
    events, slug, turn = run_dir / "events.jsonl", None, 0

    def log(**kw):
        kw["t"] = round(time.time(), 2)
        if slug:
            kw["map"] = slug
        with open(events, "a", encoding="utf-8") as f:
            f.write(json.dumps(kw) + "\n")

    env = None
    net = make_net(cfg.get("_net"), n_in, n_act)
    st = {"bad": 0, "tests": 0, "warned": False}
    while True:
        T.watchdog_off()                                 # waiting for the next test is not a hang (hang.txt)
        msg = inbox.get()
        if msg is None:
            break
        t_test = time.time()
        try:
            if maps:                                         # the next map that has been finished at least once
                order = [maps[(turn + k) % len(maps)] for k in range(len(maps))]
                nxt = next((m for m in order if (Path(m[1]) / "best_run.json").exists()), None)
                if nxt is None:
                    continue
                turn = maps.index(nxt) + 1
                if nxt[2] != slug and env is not None:       # one test gym at a time
                    env.close()
                    env = None
                cfg, run_dir, slug = nxt[0], Path(nxt[1]), nxt[2]
                T.about(slug)
            if env is None:
                sid = opened.any(turn - 1) if opened else 0       # the map a car has open: opening it again costs memory
                env = T.TMEnv(dict(cfg, _sid=sid) if sid else cfg, run_dir, shorten=False, role="champion test")
            load_net(net, msg["sd"])
            pt = run_dir / "champion.pt"
            if T.champion_test(env, cfg, run_dir, lambda sd: run_lap(env, net, cfg, sd, msg.get("steps", 1e12)),
                               T.test_tries(cfg, run_dir),              # 8 when close to the PB
                               lambda: T.atomic_save(pt, lambda p: torch.save(msg["sd"], p)), log, st, msg["lap_n"],
                               pt if cfg["iqn_rollback"] and not maps else None, msg["avg"]):
                env.close()
                env = None
        except Exception as e:
            T.say(f"Champion test failed: {str(e)[:120]}")
            if env is not None:
                env.close()                              # else its TICK gym stays open
            env = None
        finally:
            busy.value = 0
            if tstat is not None:
                tstat[0] += 1
                tstat[1] += time.time() - t_test
    if env is not None:
        env.close()


# --- training ---------------------------------------------------------------------------------------
def eps_points(cfg):
    """Random-action schedule from the settings: 1.0 for the first steps, then mid, then end."""
    f, m, e = cfg["iqn_eps_full_steps"], max(cfg["iqn_eps_mid_steps"], cfg["iqn_eps_full_steps"] + 1), cfg["iqn_eps_end_steps"]
    return [(0, 1.0), (f, 1.0), (m, cfg["iqn_eps_mid"]), (max(e, m + 1), cfg["iqn_eps_end"])]


PUBLISH_EVERY = 20        # learner updates between weight copies to the driving network (Linesight-style)
PROF_EVERY = float(os.environ.get("TMAI_PROF_S", 300))     # profiling summary every 5 min


def gap_note(gaps):
    """Fragility gauge text for the 5-min line: value gap between the best and 2nd-best action (argmax picks)."""
    if not gaps:
        return ""
    a = np.asarray(gaps, np.float64)
    return (f" Action gaps (best vs 2nd): median {np.median(a):.4f}, 10% of picks below {np.percentile(a, 10):.4f}"
            f" ({len(a)} picks).")


def pick_device(cfg):
    want = cfg["iqn_device"]
    if want == "cpu":
        return "cpu"
    ok = torch.cuda.is_available()
    if want == "cuda" and not ok:
        T.say("IQN: 'cuda' was chosen but PyTorch sees no GPU (CPU-only PyTorch?); learning on the CPU")
    if ok:
        try:                                         # busy / out of memory / broken driver: use the CPU instead
            x = torch.ones(256, 256, device="cuda")
            float((x @ x).sum())
            del x
        except Exception as e:
            T.say(f"IQN: the GPU can't be used right now ({type(e).__name__}: {str(e)[:100]}); learning on the CPU")
            ok = False
    return "cuda" if ok else "cpu"


# --- replay memory in shared memory (the cars' process writes, the learner process samples) -------------
class SharedReplay(Replay):
    """Every observation is stored once (2026-12-25; before: twice, as the start of one experience and as the end of the one
    N_STEP earlier). An experience holds the places of its two observations in `f` / `b`. Only the owner adds: it counts how
    many experiences use a place (`uses`) and gives it away again at 0."""
    RECENT = 2048                                  # the newest observations add() recognises when they come again

    def __init__(self, cap, dim, names=None, bits=()):
        from multiprocessing import shared_memory
        nb, m = sum(b - a for a, b in bits), n_frames(cap)
        rows = [("at", (cap,), np.int32), ("at2", (cap,), np.int32), ("a", (cap,), np.int16), ("r", (cap, N_STEP), np.float32),
                ("k", (cap,), np.int8), ("end", (cap,), np.int8), ("c", (cap,), np.float32), ("p", (cap,), np.float32)]
        frames = [("f", (m, dim - nb), np.float16)] + ([("b", (m, (nb + 7) // 8), np.uint8)] if nb else [])
        self.cap, self.shms, self.names, self.owner = cap, [], {}, names is None
        self.raw, self.raw_f = {}, {}              # the arrays with one row per experience / per observation (save / load)
        for f, shape, dt in rows + frames + [("ctr", (2,), np.int64), ("pm", (1,), np.float32)]:
            size = max(1, int(np.prod(shape)) * np.dtype(dt).itemsize)
            shm = shared_memory.SharedMemory(create=True, size=size) if self.owner else _attach(names[f])
            self.shms.append(shm)
            self.names[f] = shm.name
            setattr(self, f, np.ndarray(shape, dt, buffer=shm.buf))
            if f not in ("ctr", "pm"):
                (self.raw_f if (f, shape, dt) in frames else self.raw)[f] = getattr(self, f)
        if self.owner:
            self.ctr[:] = 0
            self.pm[:] = 1.0
            self.uses = np.zeros(m, np.int32)
            self.top, self.free = 0, []            # places from top on were never used; free = given back
            self.recent, self.key = OrderedDict(), {}     # id(observation) -> (place, observation); place -> id
            self.total = self.gone = 0             # experiences added so far; the ones before `gone` gave their places up early
        self.frames = BitObs(self.f, self.b, dim, bits) if nb else self.f
        self.o, self.o2 = Seen(self.frames, self.at, dim), Seen(self.frames, self.at2, dim)

    def _drop(self, j):
        """Experience j no longer needs its two observations."""
        for x in (int(self.at[j]), int(self.at2[j])):
            self.uses[x] -= 1
            if not self.uses[x]:
                self.free.append(x)
                self.recent.pop(self.key.pop(x, None), None)

    def _place(self, o, oldest):
        """Where observation o is stored; stored now unless it is one of the RECENT ones (the same array object).
        oldest: number of the oldest experience that stays."""
        got = self.recent.get(id(o))
        if got is not None:
            self.uses[got[0]] += 1
            return got[0]
        while not self.free and self.top == len(self.uses):
            # more lap / try ends than n_frames expects: the oldest experiences go early. Each becomes a copy of the newest that
            # is never picked (priority 0), so nobody can read an observation that isn't there any more
            q, new = max(self.gone, oldest), (self.total - 1) % self.cap
            self.gone, q = q + 1, q % self.cap
            self.uses[[self.at[new], self.at2[new]]] += 1 if self.at[new] != self.at2[new] else 2
            self._drop(q)
            for f, x in self.raw.items():
                x[q] = 0.0 if f == "p" else x[new]
        x = self.free.pop() if self.free else self.top
        self.top = max(self.top, x + 1)
        self.frames[x] = o
        self.uses[x] = 1
        self.recent[id(o)], self.key[x] = (x, o), id(o)
        if len(self.recent) > self.RECENT:
            self.key.pop(self.recent.popitem(last=False)[1][0])
        return x

    def add(self, o, a, rs, k, o2, end, c):
        j, n = self.i, self.n
        oldest = self.total - n
        if n == self.cap:
            self._drop(j)
            oldest += 1
        x, x2 = self._place(o, oldest), self._place(o2, oldest)
        self.at[j], self.at2[j], self.a[j], self.k[j], self.end[j], self.c[j] = x, x2, a, k, end, c
        self.r[j] = 0.0
        self.r[j, :k] = rs
        self.p[j] = self.pm[0]
        self.total += 1
        self.i, self.n = (j + 1) % self.cap, min(n + 1, self.cap)

    def sample_raw(self, b, idx=None):
        o, a, r, k, o2, end, c = super().sample_raw(b, idx)
        return o, a.astype(np.int64), r, k.astype(np.int64), o2, end, c

    i = property(lambda self: int(self.ctr[0]), lambda self, v: self.ctr.__setitem__(0, v))
    n = property(lambda self: int(self.ctr[1]), lambda self, v: self.ctr.__setitem__(1, v))

    PIECE = 64 << 20                               # bytes per read / write

    def pieces(self, x, a, b):
        """Rows a..b of x in pieces, feeding the freeze guard."""
        step = max(1, self.PIECE // x.strides[0])
        for j in range(a, b, step):
            T.watchdog()
            yield x[j:min(j + step, b)]

    def size(self):
        """Bytes save() writes."""
        return (self.n * sum(x.strides[0] for x in self.raw.values()) + self.top * sum(x.strides[0] for x in self.raw_f.values()))

    def layout(self):
        return [[f, x.dtype.str, list(x.shape[1:])] for f, x in {**self.raw, **self.raw_f}.items()]

    def save(self, path, meta):
        """All experiences into one file, the oldest first, then the observations, straight from the shared memory (no extra RAM).
        First line = json header: meta (what must be the same to load it, + "steps"), number of experiences and observations, row
        layout, highest priority."""
        n, i, tmp = self.n, self.i if self.n == self.cap else 0, Path(f"{path}.tmp")       # i: the oldest row
        try:
            with open(tmp, "wb") as f:
                f.write(json.dumps({"meta": dict(meta, rows=self.layout()), "n": n, "obs": self.top, "pm": float(self.pm[0])}).encode()
                        + b"\n")
                for x, ab in [(x, ((i, n), (0, i))) for x in self.raw.values()] + [(x, ((0, self.top),)) for x in self.raw_f.values()]:
                    for a, b in ab:
                        for part in self.pieces(x, a, b):
                            f.write(part)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        except BaseException:                      # disk full, Ctrl+C: no half file of 1-2 GB stays behind
            tmp.unlink(missing_ok=True)
            raise
        return n

    def load(self, path, meta):
        """Fill this still empty memory from save()'s file: the newest experiences that fit. Returns how many; an error says
        why it can't be used, and the memory stays empty (n is written last: the learner waits for it)."""
        with open(path, "rb") as f:
            h = json.loads(f.readline(1 << 20))
            mine, old = json.loads(json.dumps(dict(meta, rows=self.layout()))), h["meta"]
            bad = [k for k in {**mine, **old} if k != "steps" and mine.get(k) != old.get(k)]
            if bad:
                raise ValueError("made with other settings: " + ", ".join(bad))
            if abs(old["steps"] - mine["steps"]) > 300_000:
                raise ValueError(f"saved at {old['steps']:,} steps, the network has {mine['steps']:,}")
            n, n_obs, at = int(h["n"]), int(h["obs"]), {}
            pos = f.tell()
            for arrays, rows in ((self.raw, n), (self.raw_f, n_obs)):
                for k, x in arrays.items():
                    at[k] = pos                    # where each array starts in the file
                    pos += rows * x.strides[0]
            if os.path.getsize(path) != pos:
                raise ValueError("the file is not complete")

            def read(k, a, b, x):
                """Rows a..b of the file's array k into x, in pieces."""
                f.seek(at[k] + a * x.strides[0])
                for part in self.pieces(x, 0, b - a):
                    if f.readinto(part) != part.nbytes:
                        raise ValueError("the file is not complete")

            places = {k: np.empty(n, np.int32) for k in ("at", "at2")}
            for k, x in places.items():
                read(k, 0, n, x)
                if n and not 0 <= x.min() <= x.max() < n_obs:
                    raise ValueError("the file is damaged")
            m = min(n, self.cap)
            while True:                            # the newest m experiences and the observations they need
                need = np.zeros(n_obs, bool)
                for x in places.values():
                    need[x[n - m:]] = True
                over = int(need.sum()) - len(self.f)
                if over <= 0:
                    break
                m -= over // 2 + 1
            for k, x in self.raw.items():
                if k not in places:
                    read(k, n - m, n, x)
            new = np.cumsum(need) - 1              # old place -> new place
            for k, x in places.items():
                self.raw[k][:m] = new[x[n - m:]]
            for k, x in self.raw_f.items():
                step, j = max(1, self.PIECE // x.strides[0]), 0
                for a in range(0, n_obs, step):
                    part = np.empty((min(step, n_obs - a),) + x.shape[1:], x.dtype)
                    read(k, a, a + len(part), part)
                    part = part[need[a:a + len(part)]]
                    x[j:j + len(part)] = part
                    j += len(part)
        self.top, self.total = int(need.sum()), m
        self.uses[:] = np.bincount(self.at[:m], minlength=len(self.uses)) + np.bincount(self.at2[:m], minlength=len(self.uses))
        self.pm[0] = h["pm"]
        self.i, self.n = m % self.cap, m
        return m

    def close(self):
        for f in ("o", "o2", "frames", "at", "at2", "a", "r", "k", "end", "c", "ctr", "p", "pm", "f", "b", "raw", "raw_f"):
            setattr(self, f, None)
        shms, self.shms = self.shms, []            # idempotent: unlink exactly once
        for shm in shms:
            try:
                shm.close()
            except Exception:
                pass
            if self.owner:
                try:
                    shm.unlink()
                except Exception:
                    pass


def replay_meta(cfg, run_dir, dim, n_act, steps):
    """What makes old experiences useless when it changes (+ the step count). format: raise it when an input's meaning changes."""
    return {"format": 1, "dim": dim, "bits": bit_cols(cfg), "nstep": N_STEP, "n_act": n_act, "ticks": cfg["ticks_per_step"],
            "cut": bool(cfg.get("_iqn_cut")), "weights": T.run_rewards(run_dir) or {k: cfg.get(k) for k in cfgmod.WEIGHTS},
            **{k: bool(cfg.get(k)) for k in ("_recall", "_surf2", "_grip", "_ghost_in")}, "steps": int(steps)}


def save_memory(buf, run_dir, meta):
    """Stop: the driving memory goes to replay.bin, so the next start learns on at once. File trouble costs only the file."""
    t0, gb = time.time(), buf.size() / 1e9
    try:
        free = shutil.disk_usage(run_dir).free / 1e9
        if free < gb + 5:
            T.say(f"Driving memory not saved: it needs {gb:.1f} GB + 5 GB to spare, the disk has {free:.1f} GB free")
            return
        n = buf.save(run_dir / "replay.bin", meta)
        T.say(f"Driving memory saved: {n:,} experiences ({gb:.2f} GB) in {time.time() - t0:.0f} s")
    except Exception as e:
        T.say(f"Driving memory not saved ({type(e).__name__}: {str(e)[:100]})")


def load_memory(buf, run_dir, meta):
    """Start: replay.bin of the last stop back into the memory. The file is deleted either way: it can never be out of date."""
    f, t0 = run_dir / "replay.bin", time.time()
    if not f.exists():
        return
    try:
        if not meta["steps"]:
            raise ValueError("this training starts from zero")
        gb, n = f.stat().st_size / 1e9, buf.load(f, meta)
        T.say(f"Driving memory of the last session loaded: {n:,} experiences ({gb:.2f} GB) in {time.time() - t0:.0f} s")
    except Exception as e:
        T.say(f"Driving memory of the last session not used ({str(e)[:150] or repr(e)}); collecting a new one")
    try:
        f.unlink()
    except OSError as e:
        T.say(f"Could not delete replay.bin ({str(e)[:80]})")


def flat_size(net):
    return sum(v.numel() for v in net.state_dict().values())


def sd_to_flat(sd, out):
    np.copyto(out, torch.cat([v.detach().reshape(-1).float().cpu() for v in sd.values()]).numpy())


def cars_net(net, name, k, tau):
    """What a car needs to work out net.prefer itself (npq.CarNet): where the weights are and how they are laid out."""
    layout, i = [], 0
    for key, v in net.state_dict().items():
        layout.append((key, tuple(v.shape), i))
        i += v.numel()
    canon = tuple(getattr(net, c).numpy() for c in ("c_perm", "c_sign", "c_cols", "c_act")) if net.canon else None
    return {"name": name, "n": i, "layout": layout, "k": k, "canon": canon, "tau": tau}


def flat_to_sd(net, flat):
    sd, i = {}, 0
    for k, v in net.state_dict().items():
        sd[k] = torch.from_numpy(np.array(flat[i:i + v.numel()], np.float32)).view_as(v).to(v.dtype)
        i += v.numel()
    return sd


AVG_MIN = 50              # weight copies the average needs before a test drives it (~25 s at 40 updates/s)


class AvgNet:
    """Every second champion test of a one-map run (IQN v1, iqn_ema off) drives this: the parameters averaged over the last
    ~50 weight copies, the buffers (input statistics) of the newest network. Why: two saves a minute apart agree on 37 % of
    the actions (caelid_from_universal); averaged, half the jitter at the same mean lap (2D test track). The cars, latest.pt and the
    no-random laps keep the newest network."""

    def __init__(self):
        self.flat, self.n, self.swap = None, 0, 0

    def add(self, flat, swap):
        """One weight copy (sd_to_flat). swap = ctr[6]: the learner put another network in place, never mix the two."""
        if self.flat is None or swap != self.swap:
            self.flat, self.n, self.swap = torch.tensor(flat), 0, swap
        else:
            self.flat.lerp_(torch.from_numpy(flat), 1.0 / AVG_MIN)
            self.n += 1

    def sd(self, net):
        avg, pars = flat_to_sd(net, self.flat.numpy()), dict(net.named_parameters())
        return {k: avg[k] if k in pars else v.clone() for k, v in net.state_dict().items()}


# --- learner data path (caelid_13 P3): the GPU never waits for the host --------------------------------------
# Measured on the GTX 1650 (hid 512, factored 164 actions, 300k replay, PER): the GPU math is ~23 ms per update,
# the host part ~2.5 ms (PER cumsum + sampling, replay gather, n-step numpy, copies) and the per-update priority
# read-back (.cpu()) made the CPU wait for the GPU each update, so the host part ran while the GPU sat idle.
# Now (CUDA only): replay rows are gathered straight into page-locked buffers (two sets, used in turn) and copied
# with non_blocking; the new priorities are copied back without waiting and written into the replay one update
# later (`per_defer`), after the next update's GPU work is queued. Same sampling scheme and math: the cumulative
# sum was already up to PER_REFRESH updates old; a batch now misses only the previous update's priorities too.
class PinnedBatch:
    """Two sets of page-locked host buffers for one batch (float16 obs, obs2, packed small columns, IS weights);
    a set is reused two updates later, after its copies have finished (event)."""

    def __init__(self, b, dim):
        def pin(shape, dt):
            return torch.empty(shape, dtype=dt, pin_memory=True).numpy()
        self.sets = [{"o": pin((b, dim), torch.float16), "o2": pin((b, dim), torch.float16),
                      "small": pin((b, 5), torch.float32), "w": pin((b,), torch.float32), "ev": None}
                     for _ in range(2)]
        self.j = 0

    def take(self):
        s = self.sets[self.j]
        self.j ^= 1
        if s["ev"] is not None:
            s["ev"].synchronize()
        return s


def sample_batch(buf, rlock, st, per, steps, dev):
    """Indices (PER or uniform), IS weights and the replay rows of one batch. CUDA: the float16 observations are
    gathered into a page-locked set (st['pin']); returns (idx, w, o16, ac, r, k, o216, end, c, pinned set or None)."""
    idx = w = None
    if per:                                                     # prioritized replay: P(i) ~ p_i (= |TD|^alpha)
        nb = buf.n
        if st["cum"] is None or st["ctr"][2] % PER_REFRESH == 0 or st["cn"] != nb:
            st["cum"], st["cn"] = per_table(buf.p[:nb]), nb
        idx, w = per_sample(buf.p[:nb], st["cum"], BATCH, sched(PER_BETA, steps), np.random)
    if dev == "cpu" or not st.get("defer", True):
        with rlock:
            o16, ac, r, k, o216, end, c = buf.sample_raw(BATCH, idx)
        return idx, w, o16, ac, r, k, o216, end, c, None
    if st.get("pin") is None:
        st["pin"] = PinnedBatch(BATCH, buf.o.shape[1])
    s = st["pin"].take()
    if idx is None:
        idx = np.random.randint(0, buf.n, BATCH)
    with rlock:
        buf.o.take(idx, out=s["o"]) if isinstance(buf.o, Seen) else np.take(buf.o, idx, axis=0, out=s["o"])
        buf.o2.take(idx, out=s["o2"]) if isinstance(buf.o2, Seen) else np.take(buf.o2, idx, axis=0, out=s["o2"])
        ac, r, k, end, c = buf.a[idx].astype(np.int64), buf.r[idx], buf.k[idx].astype(np.int64), buf.end[idx], buf.c[idx]
    if per:
        s["w"][:] = w
    return (idx if per else None), (s["w"] if per else None), s["o"], ac, r, k, s["o2"], end, c, s


def per_apply(buf, idx, td_mean):
    """Writes new priorities (mean |TD| of each sample, float32 host array) into the replay."""
    pn = (td_mean.astype(np.float64) + PER_EPS) ** PER_ALPHA
    buf.p[idx] = pn.astype(np.float32)
    # new samples enter at the RECENT max (decays), so one blow-up can't give every later sample a huge priority
    buf.pm[0] = max(0.999 * float(buf.pm[0]), float(pn.max()))


def per_flush(st, buf):
    """Applies the priorities still waiting from the last update (before save / priority reset / exit / reads)."""
    pend = st.pop("pend", None)
    if pend is not None:
        idx, h, ev = pend
        ev.synchronize()
        per_apply(buf, idx, h)


def per_defer(st, buf, td_mean, idx, dev):
    """New priorities of this update: CPU / defer off = written now (old behaviour, one sync); CUDA = copied back
    without waiting and written one update later, while the GPU works on the next update."""
    if dev == "cpu" or not st.get("defer", True):
        per_apply(buf, idx, td_mean.cpu().numpy())
        return
    if st.get("pbuf") is None:
        st["pbuf"], st["pj"] = [torch.empty(BATCH, dtype=torch.float32, pin_memory=True) for _ in range(2)], 0
    h = st["pbuf"][st["pj"]]
    st["pj"] ^= 1
    h.copy_(td_mean, non_blocking=True)
    ev = torch.cuda.Event()
    ev.record()
    old, st["pend"] = st.get("pend"), (idx.copy(), h.numpy(), ev)
    if old is not None:                                         # the previous update's priorities (GPU done by now)
        old[2].synchronize()
        per_apply(buf, old[0], old[1])


# one learner update, split out of learner_proc (same math: targets, loss, PER priorities + IS weights, Adam with
# grad clip, soft target update, input statistics). What changed is where the work runs: float16 observations go to
# the device as they are, the time-left column, R, the bootstrap discount and the action are one packed copy, and the
# loss / mean Q stay on the device until flush_stats() (every PUBLISH_EVERY updates; the averages are the same).
def learn_step(net, tgt, opt, buf, rlock, cfg, steps, H, per, norm_on, horizon, tl_ls, st, dev):
    """st: {'ctr': shared counters, 'cum': PER cumulative sum, 'acc': device [loss sum, q sum] since the last flush,
    'n': updates since the flush, 'busy': update seconds since the flush, 'pars': (tgt params, net params)}.
    Returns the loss as a device tensor (not synced)."""
    ctr = st["ctr"]
    b0 = time.perf_counter()
    gamma = gamma_at(cfg, steps)
    idx, w, o16, ac, r, k, o216, end, c, pin = sample_batch(buf, rlock, st, per, per_map(cfg, steps), dev)   # data path (above)
    nb = pin is not None                                       # page-locked host buffers: copies don't block
    isw = torch.from_numpy(w).to(dev, non_blocking=nb) if per else None
    Hn = H
    if cfg.get("_iqn_mr_end"):                                 # growing mini-race: H now, inputs / H_max
        H, Hn = mr_len(cfg, steps)
    tau = sample_tau(H, BATCH, tl_ls)                          # time left in this sample's mini-race
    # horizon "minirace" (Linesight, new runs): a mini-race that ends inside these k steps stops there (no
    # bootstrap). "bootstrap" (runs from before): such a sample takes its full k steps and bootstraps.
    # a failed race keeps paying the time cost for the rest of its mini-race (giving up never pays)
    ex, fx = st.get("exit", 0.0), st.get("fail", 1.0)          # adaptive rewards (rewards.Adapt; neutral = 0, 1)
    vp = st["wp"] * 100.0 * o16[:, 0].astype(np.float32) * cfg["ticks_per_step"] / 100.0 - c if ex or fx != 1.0 else None
    R, boot, gk, left2 = nstep_target(r, k, end, c, tau, gamma, H, horizon, ex, fx, vp)
    # one packed host array -> one copy: [R, gamma^k * boot, time left / H, time left after / H, action]
    small = pin["small"] if nb else np.empty((BATCH, 5), np.float32)
    small[:, 0], small[:, 1] = R, gk
    small[:, 2], small[:, 3], small[:, 4] = tau / Hn, left2 / Hn, ac
    sm = torch.from_numpy(small).to(dev, non_blocking=nb)
    if dev == "cpu":                                           # float16 -> float32 is slow on most CPUs: convert here
        o16, o216 = o16.astype(np.float32), o216.astype(np.float32)
    x = torch.cat([torch.from_numpy(o16).to(dev, non_blocking=nb).float(), sm[:, 2:3]], 1)   # GPU: fp16 copy, converted there
    x2 = torch.cat([torch.from_numpy(o216).to(dev, non_blocking=nb).float(), sm[:, 3:4]], 1)
    if nb:                                                     # this pinned set is free again once the copies are done
        pin["ev"] = torch.cuda.Event()
        pin["ev"].record()
    ac_t = sm[:, 4].long()
    if st.get("mirror"):                                       # half of the batch as if driven on the mirrored map
        perm, sign, n_act, nm = st["mirror"]
        m = torch.rand(BATCH, device=dev) < 0.5
        x, x2 = (torch.where(m[:, None], v[:, perm] * sign, v) for v in (x, x2))
        ac_t = torch.where(m, n_act - nm - ac_t + 2 * (ac_t % nm), ac_t)     # opposite level, same throttle
    ls = st.get("learner") == "linesight"                       # Linesight learner (new runs; see LR_LS)
    lr = lr_at(st.get("learner"), per_map(cfg, steps), st.get("lr_hold", 12)) * st.get("lr_scale", 1.0)    # lr_scale: halved by the blow-up guard
    for g in opt.param_groups:
        g["lr"] = lr
    with torch.no_grad():
        z2, tau2 = boot_z(net, tgt, x2, ret_tau=True)
        tgt_z = sm[:, 0:1] + sm[:, 1:2] * z2
        if ls:                                                 # Linesight: weight samples by target spread
            slw = self_loss_clamp(tgt_z, tau2.float(), st["sl"])
    taus = torch.rand(BATCH, N_Q, device=dev)
    clear = cfg.get("iqn_clear")
    z = net.taken(x, taus, ac_t, gap=bool(clear))
    if clear:
        # advantage learning: a driven action that isn't the best one gets a lower target, by its gap to the best one. The gaps grow
        # up to 1 / (1 - iqn_clear) times, the best action's own value stays
        z, gap = z
        tgt_z = tgt_z + clear * gap.clamp(min=-CLEAR_CLIP)
    sample_loss, td = quantile_loss(tgt_z, z, taus)
    if ls:
        sample_loss = sample_loss * slw
    loss = (sample_loss * isw).mean() if isw is not None else sample_loss.mean()
    opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(net.parameters(), 30.0)
    opt.step()
    if ls:                                                      # decoupled weight decay (Linesight: lr / 50 per update)
        with torch.no_grad():
            torch._foreach_mul_(st["pars"][1], 1.0 - lr * WD_RATIO)
    if per:                                                     # new priorities: mean |TD| of each sample (per_defer)
        per_defer(st, buf, td.detach().abs().mean((1, 2)), idx, dev)
    if norm_on and ctr[2] % NORM_EVERY == 0:                   # input statistics from replay samples
        net.norm.update(net.norm_part(x))
        tgt.norm.load_state_dict(net.norm.state_dict())
    ctr[1] += BATCH
    ctr[2] += 1
    if ctr[2] % 4 == 0:                                        # soft target update
        with torch.no_grad():
            tps, ps = st["pars"]
            torch._foreach_mul_(tps, 0.98)
            torch._foreach_add_(tps, ps, alpha=0.02)
    acc = st["acc"]
    acc[0] += loss.detach()
    acc[1] += z.detach().mean()
    st["n"] += 1
    st["busy"] += time.perf_counter() - b0
    return loss.detach()


def flush_stats(st, stats, wlock):
    """Moves the device-side loss / Q sums into the shared stats (one GPU->CPU read per window)."""
    if not st["n"]:
        return
    t0 = time.perf_counter()
    v = st["acc"].tolist()                                      # waits for the window's GPU work (counted as busy)
    with wlock:
        stats[0] += v[0]
        stats[1] += v[1]
        stats[2] += st["n"]
        stats[3] += st["busy"] + (time.perf_counter() - t0)
    st["acc"].zero_()
    st["n"], st["busy"] = 0, 0.0


# --- learner process ----------------------------------------------------------------------------------
# ctr (int64): 0 steps driven (main writes), 1 samples learned, 2 updates, 3 weights version, 4 step where the LR started to
# fall early (0 = not; main writes, after 5), 5 a fast lap then (ms), 6 networks swapped by the learner (ROLLBACK, blow-up
# guard), counted with the publish of the new weights
# stats (double): 0 loss sum, 1 q sum, 2 count, 3 busy seconds
def learn_ready(buf_n, resumed, cfg):
    """May the learner learn? Needs WARMUP experiences; after a resume (resumed = a checkpoint was loaded) also
    min(iqn_resume_fill, iqn_buffer), so the loaded net isn't overfitted to a nearly empty replay memory."""
    need = WARMUP
    if resumed:
        need = max(need, min(int(cfg.get("iqn_resume_fill", 0)), int(cfg["iqn_buffer"])))
    return buf_n >= need


def blowup(hist, x):
    """True when the window mean loss x jumps far above the healthy windows of the last ~20 min (values blowing up).
    2.2 x median of 60: no hit after 2M steps on caelid_9/10/11's healthy hours, hits caelid_12's drift at 0.92."""
    return len(hist) >= 10 and x > max(2.2 * float(np.median(hist[-60:])), 0.5)


def steps_to_cpu(opt):
    """The optimizer's step counters belong on the CPU: on the GPU (where torch.load(map_location) puts them after a
    resume) each update reads them back several times per layer and waits for all the GPU's work (18 % of the learner)."""
    for s in opt.state.values():
        if torch.is_tensor(s.get("step")):
            s["step"] = s["step"].cpu()


def load_opt(opt, sd):
    """load_state_dict, but iqn_opt_eps stays as set at this start (the saved state holds the one from before)."""
    eps = [g["eps"] for g in opt.param_groups]
    opt.load_state_dict(sd)
    for g, e in zip(opt.param_groups, eps):
        g["eps"] = e
    steps_to_cpu(opt)


def cpu_snap(nets, opt, sl=None):
    """CPU copies of the state dicts of nets ({name: module}) and opt (+ the self-loss EMAs sl), for the blow-up
    guard."""
    d = {k: {n: v.detach().cpu().clone() for n, v in m.state_dict().items()} for k, m in nets.items()}
    o = copy.deepcopy(opt.state_dict())
    for s in o["state"].values():
        for k, v in s.items():
            if torch.is_tensor(v):
                s[k] = v.cpu()
    return {**d, "opt": o, "t": time.time(), **({"sl": sl.detach().cpu().clone()} if sl is not None else {})}


def keep_state(ckpt, steps, every=1_000_000, n=24):
    """A copy of latest.pt per million steps in states/ (the newest 24, ~22 MB each): one network for every map has no
    champion to roll back to, so this is how a run goes back to before it got worse (copy one over latest.pt)."""
    d = ckpt.parent / "states"
    f = d / f"latest_{int(steps) // every:04d}M.pt"
    if steps < every or f.exists():
        return
    d.mkdir(exist_ok=True)
    shutil.copyfile(ckpt, f)
    for old in sorted(d.glob("latest_*M.pt"))[:-n]:
        old.unlink()


def learner_proc(cfg, run_dir, dim, n_act, H, time_cost, rnames, rlock, ctr, stats, wbuf, wlock, stop_evt, ready_evt,
                 errq):
    import traceback
    T.raise_priority()
    set_nstep(cfg)
    set_batch(cfg)
    run_dir = Path(run_dir)
    try:
        dev = cfg.get("_iqn_dev") or pick_device(cfg)
        torch.set_num_threads(2)
        n_in = dim + 1
        try:
            net, tgt = make_net(cfg.get("_net"), n_in, n_act).to(dev), make_net(cfg.get("_net"), n_in, n_act).to(dev)
        except Exception as e:                           # GPU out of memory / busy: learn on the CPU
            if dev == "cpu":
                raise
            T.say(f"IQN: could not put the network on the GPU ({type(e).__name__}: {str(e)[:100]}); learning on the CPU")
            dev = "cpu"
            net, tgt = make_net(cfg.get("_net"), n_in, n_act), make_net(cfg.get("_net"), n_in, n_act)
        learner = cfg.get("_iqn_learner") or "classic"   # fixed per run (iqn.json "learner"; missing = classic)
        if learner == "linesight":
            opt = torch.optim.RAdam(net.parameters(), lr=1e-3, eps=cfg["iqn_opt_eps"], betas=(0.9, 0.999))
        else:
            opt = torch.optim.Adam(net.parameters(), lr=1e-3, eps=cfg["iqn_opt_eps"])
        sl_sd = None
        ckpt = run_dir / "latest.pt"
        meta = T.read_json(run_dir / "iqn.json")
        steps0, resumed, drop = 0, False, None
        ema_sd = None
        if cfg["resume"] and ckpt.exists() and meta and (meta.get("n_in"), meta.get("n_act")) != (n_in, n_act):
            ckpt.replace(run_dir / "latest.old_layout.pt")      # never load under a wrong layout, never lose it
            if (run_dir / "latest.prev.pt").exists():
                (run_dir / "latest.prev.pt").replace(run_dir / "latest.prev.old_layout.pt")
            T.say("IQN: the input layout changed; old latest.pt moved to latest.old_layout.pt, starting fresh")
        prev = run_dir / "latest.prev.pt"
        if cfg["resume"] and (ckpt.exists() or prev.exists()) and meta.get("n_in") == n_in and meta.get("n_act") == n_act:
            errs = []
            for src in (ckpt, prev):                     # latest.pt, else its backup; never start fresh silently
                if not src.exists():
                    continue
                try:
                    d = torch.load(src, map_location=dev)
                    load_net(net, d["net"])
                    load_net(tgt, d["tgt"])
                    if d.get("learner", "classic") != learner:   # never Adam state into RAdam (or back)
                        T.say(f"IQN: the saved optimizer belongs to the {d.get('learner', 'classic')} learner; "
                              f"starting a fresh {learner} optimizer")
                    elif "opt" in d:                         # not there in a run just started from another run
                        try:
                            load_opt(opt, d["opt"])
                        except Exception as e:
                            T.say(f"IQN: could not load the optimizer state ({type(e).__name__}: {str(e)[:100]}); "
                                  "starting it fresh")
                    sl_sd = d.get("sl")
                    steps0, resumed = int(d.get("steps", 0)), True
                    drop = d.get("lr_drop") if cfg.get("iqn_lr_auto") else None      # setting off = back to the normal schedule
                    ema_sd = d.get("ema")
                    T.say(f"Resumed IQN from {src.name} ({steps0:,} steps)" + (
                        f" because latest.pt could not be loaded ({errs[0]})" if errs else ""))
                    if errs and ckpt.exists():             # keep the broken file for a look, never as the backup
                        ckpt.replace(run_dir / "latest.corrupt.pt")
                    break
                except Exception as e:
                    errs.append(f"{src.name}: {type(e).__name__}: {str(e)[:150] or repr(e)}")
                    T.say(f"IQN: could not load {errs[-1]}")
            else:
                raise RuntimeError("cannot resume IQN, the saved checkpoints could not be loaded (" + "; ".join(errs)
                                   + "). Nothing was overwritten. Fix or move the files aside (or turn off "
                                   "'Resume') to start fresh.")
        elif (cfg["resume"] and (run_dir / "champion.pt").exists() and meta.get("n_in") == n_in
              and meta.get("n_act") == n_act):
            try:                                            # latest.pt missing: continue from the champion
                sd = torch.load(run_dir / "champion.pt", map_location=dev)
                load_net(net, sd)
                load_net(tgt, sd)
                resumed = True
                steps0 = cfgmod.run_summary(run_dir)["steps"]   # champion.pt holds no step count: the last logged one
                T.say("!" * 12 + " Resumed IQN from champion.pt because latest.pt is missing " + "!" * 12)
            except Exception as e:
                T.say("!" * 12 + f" STARTING FROM SCRATCH because champion.pt could not be loaded ({str(e)[:80]}) "
                      + "!" * 12)
                tgt.load_state_dict(net.state_dict())
        else:
            if not cfg["resume"] and (ckpt.exists() or (run_dir / "champion.pt").exists()):
                T.say("!" * 12 + " STARTING FROM SCRATCH because 'Resume from latest checkpoint' is off " + "!" * 12)
                if ckpt.exists():                            # keep the old network + its layout, never overwrite them
                    stamp = time.strftime("%Y%m%d_%H%M%S")
                    ckpt.replace(run_dir / f"latest.{stamp}.pt")
                    T.write_json(run_dir / f"iqn.{stamp}.json", meta)
                    T.say(f"The old network is kept as latest.{stamp}.pt")
            tgt.load_state_dict(net.state_dict())
        ema_d = float(cfg.get("iqn_ema", 0) or 0)
        ema = None
        if ema_d > 0:                                    # smoothed copy of net that the cars / tests drive
            ema = make_net(cfg.get("_net"), n_in, n_act).to(dev)
            ema_init(ema, net, ema_sd)
            ema_pp = ema_pairs(ema, net)
            T.say(f"IQN: cars drive a smoothed copy of the network (iqn_ema {ema_d:g})")
        T.write_json(run_dir / "iqn.json", {"n_in": n_in, "n_act": n_act, "levels": int(cfg.get("_iqn_levels") or 21),
                                            "modes": int(cfg.get("_iqn_modes") or 3),
                                            "per": bool(cfg.get("_iqn_per", False)),
                                            "greedy": float(cfg.get("_iqn_greedy", 0.0)),
                                            "horizon": cfg.get("_iqn_horizon", "bootstrap"),
                                            "cut": bool(cfg.get("_iqn_cut", False)),
                                            "tleft": cfg.get("_iqn_tleft", "uniform"),
                                            "ghost_in": bool(cfg.get("_ghost_in", True)),
                                            "spawn_greedy": bool(cfg.get("_iqn_spawn_greedy", False)),
                                            "recall": bool(cfg.get("_recall", False)),
                                            "surf_more": bool(cfg.get("_surf2", False)),
                                            "grip": bool(cfg.get("_grip", False)),
                                            "learner": learner,
                                            **({"warm": meta["warm"]} if resumed and meta.get("warm") else {}),
                                            **({"search": True} if cfg.get("_iqn_search_on") else {}),
                                            **({"mr_end": float(cfg["_iqn_mr_end"])} if cfg.get("_iqn_mr_end") else {}),
                                            **({"sched_x": cfg["_sched_x"]} if cfg.get("_sched_x", 1) > 1 else {}),
                                            **({"net": cfg["_net"]} if cfg.get("_net") else {})})
        ctr[0], ctr[1], ctr[2] = steps0, max(0, steps0 - WARMUP) * cfg["iqn_reuse"], 0
        ctr[4], ctr[5] = drop or (0, 0)
        buf = SharedReplay(cfg["iqn_buffer"], dim, names=rnames, bits=bit_cols(cfg))
        wnp = np.frombuffer(wbuf, dtype=np.float32)

        def publish(swap=0):
            with wlock:
                if ema is not None:
                    ema_sync(ema, net)
                sd_to_flat((ema if ema is not None else net).state_dict(), wnp)
                ctr[3] += 1
                ctr[6] += swap

        def save():
            d = {"net": net.state_dict(), "tgt": tgt.state_dict(), "opt": opt.state_dict(), "steps": int(ctr[0])}
            if ema is not None:
                d["ema"] = ema.state_dict()
            if learner != "classic":
                d["learner"], d["sl"] = learner, st["sl"].tolist()
            if ctr[4]:
                d["lr_drop"] = [int(ctr[4]), int(ctr[5])]
            try:
                T.atomic_save(ckpt, lambda p: torch.save(d, p))      # tmp + rename, previous kept as latest.prev.pt
                keep_state(ckpt, d["steps"])
            except Exception as e:
                T.say(f"IQN: saving latest.pt failed ({type(e).__name__}: {e})")

        publish()
        ready_evt.set()
        last_save = last_chk = time.time()
        st_wp = float((T.run_rewards(run_dir) or cfg).get("w_progress", cfg["w_progress"]))

        def read_adapt():
            """Adaptive rewards decided by the main process (adapt.json; missing = neutral)."""
            f = run_dir / "adapt.json"
            d = T.read_json(f) if horizon == "minirace" else {}
            if "exit" in st and not d and f.exists():        # file locked for a moment: keep the values
                return
            st["exit"], st["fail"] = float(d.get("exit_s", 0.0)) * 100.0 / cfg["ticks_per_step"], float(d.get("fail_x", 1.0))

        per, norm_on = bool(cfg.get("_iqn_per")), bool(cfg.get("obs_norm", True))
        T.say("IQN: prioritized replay " + ("on (alpha 0.6, beta 0.4 -> 1)" if per else "off (uniform sampling)")
              + ", input normalisation " + ("on" if norm_on else "off"))
        horizon, tl_ls = cfg.get("_iqn_horizon", "bootstrap"), cfg.get("_iqn_tleft") == "linesight"
        st = {"ctr": ctr, "cum": None, "acc": torch.zeros(2, device=dev), "n": 0, "busy": 0.0,
              "pars": (list(tgt.parameters()), list(net.parameters()))}
        st["learner"], st["wp"], sx = learner, st_wp, cfg.get("_sched_x", 1)
        read_adapt()
        if net.canon:
            T.say("IQN: every bend is seen from the same side (flipped left-right if needed): what it learns in one direction counts in the other")
        elif cfg["run_type"] == "base" and cfg["algo"] == "iqn" and cfg.get("iqn_mirror", True):
            perm, sign = T.mirror_inputs(bool(cfg.get("_recall")), bool(cfg.get("_surf2")), bool(cfg.get("_grip")))
            st["mirror"] = (torch.from_numpy(np.append(perm, dim)).to(dev), torch.from_numpy(np.append(sign, 1.0).astype(np.float32))
                            .to(dev), n_act, int(cfg["_iqn_modes"]))               # + the time-left input
            T.say("IQN: half of what it learns from is mirrored left-right, like driving every map's mirror image too")
        if learner == "linesight":                       # self-loss EMAs [typical, typical clamped] (Linesight: 0.01)
            st["sl"] = torch.tensor([float(v) for v in (sl_sd or (0.01, 0.01))], device=dev)
            hold = lr_hold(cfg, ctr)
            T.say(f"IQN learner: Linesight (RAdam, weight decay lr/50, self-loss clamp 4, LR 1e-3 -> 5e-5 at {3 * sx}M, "
                  f"held to {round(hold * sx, 1):g}M" + (" when the usual lap stopped improving" if ctr[4] else
                                                " or until the usual lap stops improving" if cfg.get("iqn_lr_auto") else "")
                  + f", 1e-5 at {round((hold + 3) * sx, 1):g}M" + (" or 3M steps later)" if cfg.get("iqn_lr_auto") and not ctr[4] else ")")
                  + (f": {sx}x longer, every map gets its full early phase" if sx > 1 else ""))
        else:
            T.say("IQN learner: classic (Adam, LR 5e-5 at 3M -> 1e-5 at 15M)")
        T.say(f"IQN: optimizer brake {cfg['iqn_opt_eps']:g}, clearer choices " + (f"x{cfg['iqn_clear']:g}" if cfg["iqn_clear"] else "off")
              + f", {BATCH} samples per learning step (iqn_opt_eps, iqn_clear, iqn_batch)")
        # blow-up guard: window mean losses (WIN updates each), CPU snapshots every 10 healthy windows.
        # shortcut: st["lr_scale"] is not saved in latest.pt, a resume learns at full speed again
        guard, WIN = bool(cfg.get("iqn_blowup_guard", True)), 700
        guard_from = 2e6 * sx + (WARM_STEPS if resumed and meta.get("warm") else 0)      # a new map: early swings again
        hist, snaps, lsum, ln, last_blow = [], [], torch.zeros((), device=dev), 0, 0.0
        st["lr_scale"] = 1.0
        nets = {"net": net, "tgt": tgt, **({"ema": ema} if ema is not None else {})}
        fill = min(cfg.get("iqn_resume_fill", 0), cfg["iqn_buffer"]) if resumed else 0
        refilling = fill > WARMUP
        if refilling:                                   # cars drive the loaded weights meanwhile (nothing published)
            T.say(f"Resume: refilling the replay memory with {fill:,} experiences before learning")
        while not stop_evt.is_set():
            now = time.time()
            if refilling and learn_ready(buf.n, resumed, cfg):
                refilling = False                       # no burst: reuse counts from here, not from steps0
                ctr[1] = max(0, int(ctr[0]) - WARMUP) * cfg["iqn_reuse"]
                T.say(f"Resume: replay memory refilled ({buf.n:,} experiences), learning again")
            if now - last_chk > 2.0:
                last_chk = now
                read_adapt()
                if (run_dir / "ROLLBACK").exists():
                    try:
                        sd = torch.load(run_dir / "champion.pt", map_location=dev)
                        load_net(net, sd)
                        load_net(tgt, sd)
                        if ema is not None:
                            ema.load_state_dict(net.state_dict())
                        publish(swap=1)
                    except Exception as e:
                        T.say(f"Rollback failed ({str(e)[:60]})")
                    (run_dir / "ROLLBACK").unlink(missing_ok=True)
            if now - last_save > 60:
                last_save = now
                save()
            steps = int(ctr[0])
            if refilling or buf.n < WARMUP or ctr[1] >= (steps - WARMUP) * cfg["iqn_reuse"]:
                time.sleep(0.002)                         # ahead of the target: wait for more driving
                continue
            st["lr_hold"] = lr_hold(cfg, ctr)
            loss = learn_step(net, tgt, opt, buf, rlock, cfg, steps, H, per, norm_on, horizon, tl_ls, st, dev)
            if ema is not None:
                ema_update(ema_pp, ema_d)
            if guard:
                lsum += loss.detach().float()
                ln += 1
            if guard and ln == WIN and steps < guard_from:          # early learning swings are normal (caelid_9 too)
                ln = 0
                lsum.zero_()
            elif guard and ln == WIN:
                x, ln = float(lsum.item()) / WIN, 0
                lsum.zero_()
                if not blowup(hist, x):
                    hist.append(x)
                    if len(hist) % 30 == 0:                # ~10 min apart, keep two; restore the older (10-20 min back)
                        snaps = (snaps + [cpu_snap(nets, opt, st.get("sl"))])[-2:]
                elif now - last_blow > 1200:               # at most once per 20 min
                    last_blow = now
                    if not snaps:
                        T.say(f"IQN: learning blew up (loss {hist[-1]:.2f} -> {x:.2f}) but there is no earlier "
                              "state to go back to yet")
                    else:
                        s = snaps[0]
                        for k, m in nets.items():
                            m.load_state_dict(s[k])
                        load_opt(opt, s["opt"])
                        if "sl" in s:
                            st["sl"].copy_(s["sl"])
                        per_flush(st, buf)
                        with rlock:                         # forget the blown-up priorities
                            buf.pm[0] = 1.0
                            np.minimum(buf.p[:buf.n], 1.0, out=buf.p[:buf.n])
                        st["cum"] = None
                        st["lr_scale"] = max(0.125, st["lr_scale"] / 2)
                        publish(swap=1)
                        T.say(f"IQN: learning blew up (loss {hist[-1]:.2f} -> {x:.2f}): learner rolled back "
                              f"~{(time.time() - s['t']) / 60:.0f} min and now learns at x{st['lr_scale']:g} speed")
                        hist, snaps = [], [s]                      # new baseline after the rollback
            if ctr[2] % PUBLISH_EVERY == 0:                            # fresh weights for the cars, stats
                publish()
                flush_stats(st, stats, wlock)
        flush_stats(st, stats, wlock)
        per_flush(st, buf)
        save()
        buf.close()
    except Exception as e:
        T.say("!" * 12 + f" IQN learner stopped: {type(e).__name__}: {e} " + "!" * 12)
        errq.put(traceback.format_exc()[-1500:])
        ready_evt.set()


# --- training (driving loop) ----------------------------------------------------------------------------
def freeze_iqn_rewards(cfg, run_dir):
    """A NEW IQN v1 run freezes the Linesight rewards (progress 0.03 per m, time 0.06 per 50 ms, nothing else) in its
    rewards.json, so Settings weights (shared with PPO) never change it. Existing runs (a model and resume on), runs
    with an existing rewards.json and iqn_rewards "settings" are left alone. Returns True when it wrote the file."""
    run_dir = Path(run_dir)
    if cfg.get("algo") != "iqn" or cfg.get("iqn_rewards", "linesight") != "linesight":
        return False
    if (run_dir / "rewards.json").exists():
        return False
    has_model = any((run_dir / n).exists() for n in ("latest.pt", "latest.prev.pt", "champion.pt"))
    if has_model and cfg.get("resume", True):
        return False
    w = {k: 0.0 for k in cfgmod.ALL_TERMS}
    w.update({k: 0.0 for k in cfgmod.WEIGHTS})
    w.update(cfgmod.LINESIGHT)
    w.update(cfgmod.LEGACY_SETTINGS)           # same extra keys freeze_legacy writes (no effect with these weights)
    T.write_json(run_dir / "rewards.json", {"preset": "iqn_linesight", "weights": w, "t": time.time()})
    if not (run_dir / "rewards.json").exists():
        return False
    T.say("IQN: this new run uses the Linesight rewards (progress 0.03 per m, time 0.06 per 50 ms, no checkpoint / "
          "finish / give-up bonuses), saved in rewards.json; Settings weights don't apply to it (setting "
          "iqn_rewards = settings to use Settings instead).")
    return True


def first_drives(cfg, run_dir):
    """One AI for many maps: every map that is new in the list is driven before any training on it (T.transfer, best of
    3). That is the honest score of how well it copes with a map it has never seen."""
    if not (run_dir / "latest.pt").exists() or not cfg["resume"]:
        return
    for e in cfg["map_pool"]:
        if not (run_dir / "maps" / cfgmod.map_slug(e["map"])).exists():
            try:
                T.transfer(cfg, e["map"], e["pb_file"])
            except Exception as ex:                        # a map that can't be opened must not stop the training here
                T.say(f"Could not drive the new map {e['map']}: {str(ex)[:120]}")


def train(cfg):
    run_dir, many = cfgmod.run_dir(cfg), cfg["run_type"] == "base"       # many: one network for all maps in the pool
    why = algo_conflict(cfg, run_dir) if cfg.get("resume", True) else None
    if why:
        raise SystemExit(why)
    cfg = warm_from_iqn(cfg, run_dir)
    if cfg["algo"] == "iqn2":
        cfg = iqn2_rules(cfg)
        freeze_iqn2_rewards(run_dir)
    (run_dir / "STOP").unlink(missing_ok=True)
    (run_dir / "ROLLBACK").unlink(missing_ok=True)
    (run_dir / "starts_logged.json").unlink(missing_ok=True)   # mid-start log: once per rebuild
    torch.set_num_threads(1)                                  # driving: tiny batches, one thread is fastest
    T.raise_priority(tick_too=True)
    T.ensure_tick_services(T.say)
    if not many:
        T.prepare_guide(cfg, run_dir)
        T.own_line_update(cfg, run_dir)                      # existing runs close to their PB: own line now
    events, status_file = run_dir / "events.jsonl", run_dir / "status.json"

    def log(**kw):
        kw["t"] = round(time.time(), 2)
        with open(events, "a", encoding="utf-8") as f:
            f.write(json.dumps(kw) + "\n")

    if many:                       # these judge or change the whole network by the lap times of ONE map: off
        cfg = dict(cfg, collapse_guard=False, iqn_adapt=False, stop_at_pb=False, iqn_lr_auto=False)
    guard = CollapseGuard(run_dir, cfg, log)             # collapse guard (guard.py): main process only
    t0 = time.time()

    def status(state, reason=""):
        T.write_json(status_file, {"state": state, "reason": reason, "pid": os.getpid(), "heartbeat": time.time(),
                                   "started": t0})

    n_env = cfg["envs"]
    if n_env + 3 > (os.cpu_count() or 1):
        T.say(f"Warning: {n_env} cars + learner + tester need ~{n_env + 3} CPU threads, this PC has "
              f"{os.cpu_count()}: fewer cars may run faster (try 'python tm_ai.py bench').")
    if cfg.get("sil_weight", 0) or cfg.get("aux_weight", 0):
        T.say("IQN: self-imitation, the value-net-only inputs and the aux heads are PPO features; IQN skips them.")
    cfg = layout_cfg(cfg, run_dir)
    tau_mode = act_tau_mode(cfg)
    T.say("IQN: actions picked from 8 fixed outcome levels (iqn_act_taus grid8)" if tau_mode == "grid8"
          else "IQN: actions picked from 32 random outcome levels (random32)")
    T.say(f"IQN: {cfg['_iqn_levels']} steering levels x {cfg['_iqn_modes']} throttle modes"
          + (" (gas+brake on)" if cfg["_iqn_modes"] == 4 else ""))
    if cfg["algo"] == "iqn" and not cfg["_ghost_in"]:
        T.say("IQN: the driver does not see the ghost (new runs; Linesight-style)")
    if cfg.get("_recall"):
        T.say("Recall inputs on: what the car did 0.5-2 s ago")
    if cfg.get("_surf2"):
        T.say(f"Second surface page on: 16 more material slots (+{T.N_SURF2} inputs)")
    if cfg.get("_grip"):
        T.say(f"Grip inputs on: sliding past grip, soft ground, brake malus (+{T.N_GRIP} inputs, TICK 3.6)")
    freeze_iqn_rewards(cfg, run_dir)                          # new IQN v1 runs: Linesight rewards in rewards.json
    T.reward_notice(run_dir)
    if (cfg.get("algo") == "iqn" and not (run_dir / "rewards.json").exists()
            and cfg.get("iqn_rewards", "linesight") != "settings"):
        bonus = [f"{lab} {float(cfg.get(k, 0)):g}" for k, lab in
                 (("w_checkpoint", "checkpoint"), ("w_finish", "finish"), ("w_stuck", "stuck"), ("w_offzone", "off-zone"))
                 if float(cfg.get(k, 0) or 0)]
        if bonus:
            T.say("IQN hint: this run uses checkpoint / finish / give-up bonuses (" + ", ".join(bonus) + "); the best "
                  "IQN run (caelid 45.187 s) used none of them (Linesight rewards). New IQN runs get the Linesight "
                  "rewards automatically.")
    specs = maps = None
    if many:
        status("starting")                                   # first drives + PB traces can take minutes: not a freeze
        first_drives(cfg, run_dir)
        specs, maps = T.setup_cars(cfg, run_dir, 0)          # 0: a metre pays the same on every map, like the time cost
        focus = T.MapFocus(run_dir, {slug: T.pb_ms_of(mc, md) for mc, md, slug in maps}, specs[0][2]["open"], cfg["iqn_map_focus"])
    by_slug = {slug: (mc, Path(md)) for mc, md, slug in maps or [(cfg, run_dir, None)]}
    for slug, (mc, md) in by_slug.items():
        T.about(slug)
        if many:
            T.own_line_update(mc, md)
        if T.lap_limit_warning(mc, md):
            T.say("Warning: " + T.lap_limit_warning(mc, md))
    T.about()
    pool = T.CarPool(cfg, run_dir, n_env, specs)              # cars in their own processes, not in lock-step
    dim, nvec = pool.dim, pool.nvec
    n_act = int(nvec[0] * nvec[1])
    if cfg["algo"] == "iqn" and cfg.get("_iqn_net") is not None:
        cfg["_net"] = cfg["_iqn_net"]
        T.say("IQN network: 512 wide, shared steering + throttle head (new runs; this run keeps it)"
              if cfg["_net"]["head"] == "factored" else "IQN network: 512 wide (new runs; this run keeps it)")
        if int(cfg["_net"].get("hid", 256)) > 256 and tau_mode == "random32":
            torch.set_num_threads(2)                          # driving copy of a wide net: 8 cars x 32 random quantiles
    elif cfg["algo"] == "iqn":
        T.say("IQN network: classic 256 (this run keeps its network)")
    if cfg["algo"] == "iqn2":                             # depth camera + CNN (layout: see TMEnv / IQN2Net)
        cam_n = cfg["cam_w"] * cfg["cam_h"]
        cfg["_net"] = {"arch": "iqn2", "cam": [cfg["cam_w"], cfg["cam_h"]], "fov": float(cfg["cam_fov"]),
                       "n_float": dim - 2 * cam_n, "head": cfg.get("_iqn_head", "flat"), "modes": int(nvec[1])}
        if cfg["iqn_buffer"] == cfgmod.DEFAULTS["iqn_buffer"]:
            cfg["iqn_buffer"] = 500000                    # bigger memory by default (RAM: ~2.4 GB with the camera)
        T.say(f"IQN v2: replay memory {cfg['iqn_buffer']:,} experiences, ~{cfg['iqn_buffer'] * dim * 4 / 1e9:.1f} GB RAM")
        T.say(f"IQN v2: depth camera {cfg['cam_w']} x {cfg['cam_h']} rays ({cfg['cam_fov']:g} deg, CNN), "
              f"{dim - 2 * cam_n} other inputs, {n_act} actions"
              + (f" (shared head: {nvec[0]} steering + {nvec[1]} throttle values)" if cfg["_net"]["head"] == "factored"
                 else ""))
    n_in = dim + 1
    set_nstep(cfg)
    if N_STEP != 3:
        T.say(f"IQN learns from {N_STEP}-step stretches (iqn_nstep; default 3).")
    H = max(N_STEP + 1, int(round(cfg["minirace_s"] * 100 / cfg["ticks_per_step"])))      # mini-race, in steps
    time_cost = float((T.run_rewards(run_dir) or cfg).get("w_time", cfg["w_time"])) * cfg["ticks_per_step"] / 5.0
    EPS_PTS = eps_points(cfg)

    cfg["iqn_buffer"] = replay_fit(int(cfg["iqn_buffer"]), dim, bits=bit_cols(cfg))
    ctx = mp.get_context("spawn")
    buf = SharedReplay(cfg["iqn_buffer"], dim, bits=bit_cols(cfg))
    act = make_net(cfg.get("_net"), n_in, n_act)
    rlock, wlock = ctx.Lock(), ctx.Lock()
    ctr, stats = ctx.RawArray("q", 7), ctx.RawArray("d", 4)
    wbuf = ctx.RawArray("f", flat_size(act))
    wnp = np.frombuffer(wbuf, dtype=np.float32)
    stop_evt, ready_evt, errq = ctx.Event(), ctx.Event(), ctx.Queue()
    device = pick_device(cfg)
    if device == "cuda":                                   # before the learner starts: utilisation = other programs
        load = gpuinfo.other_gpu_load()
        note = gpuinfo.gpu_note(load[0], load[1]) if load else None
        if note:
            T.say(note)
    import boot
    learner = ctx.Process(target=boot.learner, daemon=True,
                          args=(dict(cfg, _iqn_dev=device), str(run_dir), dim, n_act, H, time_cost, buf.names, rlock, ctr, stats, wbuf, wlock,
                                stop_evt, ready_evt, errq))
    learner.start()
    while not ready_evt.wait(1.0):
        if not learner.is_alive():
            break
    if not errq.empty() or not learner.is_alive():
        msg = errq.get() if not errq.empty() else "learner process ended"
        pool.close()
        buf.close()
        if T.is_low_memory(msg):
            raise T.LowMemory(T.LOW_MEM_MSG)
        raise RuntimeError("IQN learner could not start:\n" + msg)
    wver, cars_w = 0, None                  # cars_w: the same weights for the cars (npq.Weights)
    avg = AvgNet() if cfg["algo"] == "iqn" and not many and not cfg.get("iqn_ema") else None

    def refresh_act():
        nonlocal wver
        if ctr[3] != wver:
            with wlock:
                wver, swap = int(ctr[3]), int(ctr[6])
                flat = wnp.copy()
            act.load_state_dict(flat_to_sd(act, flat))
            if cars_w is not None:
                cars_w.write(flat)
            if avg is not None:
                avg.add(flat, swap)

    refresh_act()
    steps0 = int(ctr[0])                    # dashboard speed: steps driven in this session only
    load_memory(buf, run_dir, replay_meta(cfg, run_dir, dim, n_act, steps0))     # full = the learner ends its refill at once

    tester = inbox = busy = None
    tstat = ctx.RawArray("d", 2)            # tests done, seconds spent

    def start_tester():
        nonlocal tester, inbox, busy
        inbox, busy = ctx.Queue(), ctx.Value("i", 0)
        tester = ctx.Process(target=test_worker, args=(cfg, str(run_dir), n_in, n_act, inbox, busy, tstat, maps,
                                                        specs[0][2]["open"] if maps else None),
                             daemon=True)
        tester.start()

    start_tester()
    test_t0 = 0.0
    test_limit = max(cfg["test_tries"], cfg["test_tries_close"]) * (1.3 * T.time_budget(cfg) + 20.0) + 180.0

    rng = np.random.default_rng()
    pend = [[] for _ in range(n_env)]          # n-step windows per car: (obs, action, reward, greedy action)
    cut = bool(cfg.get("_iqn_cut"))             # n-step return stops before a random action (new runs)
    cur_ng = [False] * n_env                    # True = car i's current action is not the argmax pick
    C = {"laps": 0, "since": 0, "tests": 0, "full": T.full_lap_done(run_dir)}
    rb, rb_steps = {}, 0
    watch = {}                              # per map (None = the run's own map): sections, curriculum, hit ramp, hints

    def watchers(slug, n_seg):
        if slug not in watch:
            mc, md = by_slug[slug]
            watch[slug] = SimpleNamespace(stuck=T.StuckWatch(), sect=T.SectionTracker(md, mc, T.n_sections(md, n_seg)),
                                          curric=T.Curriculum(md, mc), ramp=T.HitRamp(md, mc))
        return watch[slug]

    if not many:
        watchers(None, pool.n_seg)
    adapt = T.Adapt(run_dir, cfg)
    flat_net = 0
    flat = FlatWatch(cfg.get("iqn_lr_auto") and cfg.get("_iqn_learner") == "linesight", cfg["iqn_lr_hold_m"])
    flat.seed(events, steps0)

    # search while training (plan docs/plans/search_update.md): the last n_s cars try several ways every 0.5 s
    n_s = int(cfg.get("_iqn_search") or 0) if cfg["algo"] == "iqn" else 0
    SC = set(range(n_env - n_s, n_env))
    srch = SS = None
    if n_s:
        stp = lambda sec: max(1, int(round(sec * 100 / cfg["ticks_per_step"])))
        srch = search.Search(sorted(SC), cfg["iqn_search_tries"], stp(cfg["iqn_search_s"]), stp(search.C_S), int(nvec[0]),
                             int(nvec[1]), time_cost, np.random.default_rng(int(rng.integers(2 ** 31))),
                             GAS_P.get(int(nvec[1])))
        SS = {"n": 0, "fin": 0, "best": None}
        tpend = {i: [] for i in SC}
        n_seen = max(2, srch.h // srch.c - 1)            # dedupe: first (obs, action) of rows over the last branches
        seen = {i: [set() for _ in range(n_seen)] for i in SC}   # (2 at 1.5 s; a longer lookahead overlaps more of them)
        T.say(f"IQN search: {n_s} cars try {cfg['iqn_search_tries']} ways every {search.C_S:g} s, looking "
              f"{cfg['iqn_search_s']:g} s ahead (search laps drive ~{1 + srch.K * srch.h / srch.c:.0f}x fewer real laps; "
              "that's expected)")

    def flush(p, last, end, rows):
        """Every n-step window of p to its end (end code at the last step, bootstrapping from last)."""
        for j in range(len(p)):
            w = p[j:j + N_STEP]
            kk = cut_steps(w, cut)
            if kk < len(w):                               # a random action inside: bootstrap before it
                rows.append((w[0][0], w[0][1], [x[2] for x in w[:kk]], kk, p[j + kk][0], 0, time_cost))
                continue
            ends_here = j + N_STEP >= len(p)
            o2 = last if ends_here else p[j + N_STEP][0]
            rows.append((w[0][0], w[0][1], [x[2] for x in w], len(w), o2, end if ends_here else 0, time_cost))

    def collect(i, o, a, nobs, rew, done, info, rows, pq=None):
        """One step of car i -> n-step samples (rows to add); log a finished lap. pq: a search try's own window
        list (no lap accounting)."""
        nonlocal rb, rb_steps
        if info.get("end") == "car restarted":              # hung car replaced: drop its unfinished window
            pend[i] = []
            return
        p = pend[i] if pq is None else pq
        p.append((o, int(a), float(rew), not cur_ng[i]))
        if pq is not None:
            if len(p) > N_STEP and not done:
                w = p[:N_STEP]
                kk = cut_steps(w, cut)
                rows.append((w[0][0], w[0][1], [x[2] for x in w[:kk]], kk, p[kk][0], 0, time_cost))
                p.pop(0)
            return
        if done:
            flush(pend[i], info.get("terminal_observation", nobs), end_code(info), rows)  # lap limit = not terminal
            pend[i] = []
            g, rk, sc = bool(greedy_lap[i]), bool(risk_lap[i]), i in SC
            C["laps"] += 1
            fin = bool(info.get("finished"))
            if not sc:                   # search laps are network + lookahead: they don't open or pace champion tests
                C["since"] += 1
                if fin and not info.get("mid"):
                    C["full"] = True                          # champion tests start after the first FULL finish
            log(k="lap", ms=int(info["race_ms"]) if fin else None, cp=int(info.get("cp", 0)),
                end=info.get("end", ""), mid=1 if info.get("mid") else 0, s0=int(round(info.get("start_s", 0))),
                **({"map": info["map"]} if many else {}),
                x=info.get("x"), z=info.get("z"),
                **({"ast": info["ast"]} if info.get("ast") else {}), **({"shake": info["shake"]} if info.get("shake") else {}),
                **({"greedy": 1} if g else {}),
                **({"risk": 1} if rk else {}), **({"slide": 1} if slides and slides.tried[i] else {}),
                **({"search": 1} if sc else {}),
                **({"cps": info["cps"], "cpv": info["cpv"]} if info.get("cps") and not sc else {}), car=i,
                **({"cur": 1} if info.get("cur") else {}), **{k: 1 for k in ("retry", "gain") if info.get(k)}, rnd=int(lap_rnd[i]))
            if sc:                       # search laps survive more than the net alone: no guard / sections / ramp
                SS["n"] += 1
                if fin and not info.get("mid"):
                    SS["fin"] += 1
                    SS["best"] = min(SS["best"] or 10 ** 9, int(info["race_ms"]))
                for kk, vv in (info.get("rb") or {}).items():
                    rb[kk] = rb.get(kk, 0.0) + vv
                rb_steps += int(info.get("rsteps", 0))
                return
            guard.add(info, time.time(), greedy=g)
            if guard.check(time.time()):
                flat.laps.clear()
            if g:
                if not info.get("mid"):
                    flat.add(int(ctr[0]), int(info["race_ms"]) if fin else None)
                GS["n"] += 1
                if fin and not info.get("mid"):
                    GS["fin"] += 1
                    GS["best"] = min(GS["best"] or 10 ** 9, int(info["race_ms"]))
                    GS["ms"].append(int(info["race_ms"]))
            if rk:
                RS["n"] += 1
                if fin and not info.get("mid"):
                    RS["fin"] += 1
                    RS["best"] = min(RS["best"] or 10 ** 9, int(info["race_ms"]))
            lap_rnd[i] = 0
            bursts.end(i)
            if spawn_g:                                      # decided a lap ahead: the car has already reset
                greedy_lap[i], next_g[i] = next_g[i], next_greedy()
                pool.control(i, {"spawn": next_g[i]})
            else:
                greedy_lap[i] = next_greedy()                # the car's next lap
            risk_lap[i] = (not greedy_lap[i]) and next_risk()
            if slides:
                slides.end(i, info.get("no_slide"))
            for kk, vv in (info.get("rb") or {}).items():
                rb[kk] = rb.get(kk, 0.0) + vv
            rb_steps += int(info.get("rsteps", 0))
            slug = info["map"] if many else None
            if many:
                if g and not info.get("mid"):
                    focus.add(slug, int(info["race_ms"]) if fin else None)
                focus.update(time.time())
            T.about(slug)
            w = watchers(slug, info.get("n_seg") or 1)
            for x in (w.stuck, w.sect, w.curric, w.ramp):
                x.add(info)
            T.about()
            adapt.add(info)
        elif len(pend[i]) > N_STEP:
            w = pend[i][:N_STEP]
            kk = cut_steps(w, cut)
            rows.append((w[0][0], w[0][1], [x[2] for x in w[:kk]], kk, pend[i][kk][0], 0, time_cost))
            pend[i].pop(0)

    # optional warm start: the first ~50k steps are driven by a PPO run's champion
    ppo, warm, ppo_analog = None, cfg["iqn_warm_run"], False
    if warm and int(ctr[0]) == 0:
        src = cfgmod.ROOT / "runs" / warm / "champion.zip"
        try:
            from stable_baselines3 import PPO
            if not src.exists():
                raise FileNotFoundError(f"no champion.zip in run '{warm}'")
            ppo = PPO.load(str(src), device="cpu")
            ppo_analog = not hasattr(ppo.action_space, "nvec")
            if ppo.observation_space.shape != (dim,):
                raise ValueError("that run uses a different input layout")
            T.say(f"Warm start: driving ~50k steps with the champion of PPO run '{warm}' into the replay memory ...")
        except Exception as e:
            ppo = None
            T.say(f"Warm start skipped ({str(e)[:100]})")

    # exploitation laps: a share (iqn_greedy_share) of the laps, spread round-robin over the cars, drive pure argmax
    # (no epsilon, no Boltzmann); they go into the replay and count for best_run / sections like any lap
    g_share = float(cfg.get("_iqn_greedy", 0.0))
    # risk laps: a share (iqn_risk_laps) of the other laps picks by the upper half of the predicted outcomes, so the
    # car commits to lines that are fast when they work out (a whole lap, not one random 50 ms step)
    r_share = float(cfg.get("iqn_risk_laps", 0.0))
    s_share = float(cfg.get("iqn_slide_starts", 0.0))        # practice starts that begin with a slide try, see Slides

    def share_of(share):
        """-> function: True for this share of its calls, evenly spread."""
        acc = [0.0]

        def nxt():
            acc[0] += share
            if acc[0] >= 1.0 - 1e-9:
                acc[0] -= 1.0
                return True
            return False
        return nxt

    next_greedy, next_risk = share_of(g_share), share_of(r_share)
    greedy_lap, lap_rnd = [i not in SC and next_greedy() for i in range(n_env)], [0] * n_env
    risk_lap = [(not g) and i not in SC and next_risk() for i, g in enumerate(greedy_lap)]
    bursts = Bursts(n_env, np.random.default_rng(int(rng.integers(2 ** 31))), cfg.get("iqn_burst", 0.5))
    slides = Slides(n_env, np.random.default_rng(int(rng.integers(2 ** 31))), s_share) if s_share > 0 else None
    if slides:
        slides.new = [not x for x in pool.no_slide]          # the first laps after a Start too
    # exploitation laps start from the spawn like champion tests (new runs): the car resets by itself when a lap
    # ends, so its NEXT lap is decided one lap ahead and sent to it ({"spawn": True} = no mid-track start)
    spawn_g, next_g = bool(cfg.get("_iqn_spawn_greedy")) and g_share > 0, [False] * n_env
    if spawn_g:
        next_g = [i not in SC and next_greedy() for i in range(n_env)]
        for i in range(n_env):
            if i not in SC:
                pool.control(i, {"spawn": next_g[i]})
    GS = {"n": 0, "fin": 0, "best": None, "ms": []}
    RS = {"n": 0, "fin": 0, "best": None}
    GAPS = []                                           # action-value gaps of argmax picks, reset every 5 min
    if g_share > 0:
        T.say(f"IQN: {g_share:.0%} of the training laps are exploitation laps (no random actions).")
    if r_share > 0:
        T.say(f"IQN: {r_share:.0%} of the other training laps are risk laps (pick by the best half of the outcomes).")
    if s_share > 0:
        T.say(f"IQN: {s_share:.0%} of the practice starts begin with a drift / slide try (iqn_slide_starts).")

    def policy(obs_b, steps, ids=None):
        nonlocal ppo
        if ppo is not None:
            if steps >= 50000:
                ppo = None
                T.say(f"Warm start done: {buf.n:,} experiences from the PPO champion.")
            else:
                pa, _ = ppo.predict(obs_b, deterministic=True)
                if ppo_analog:                               # analog PPO champion: nearest steering level
                    lv = np.asarray(T.STEER_LEVELS[cfg["steer_mode"]], np.float64)
                    pa = np.stack([np.abs(pa[:, :1] * 127.0 - lv[None]).argmin(1),
                                   np.clip(np.round(pa[:, 1]), 0, nvec[1] - 1)], 1).astype(np.int64)
                pa = np.minimum(pa, np.asarray(nvec) - 1)
                rnd = rng.random(len(pa)) < 0.1
                pa[rnd] = np.stack([rng.integers(nvec[0], size=rnd.sum()), rng.integers(nvec[1], size=rnd.sum())], 1)
                return pa[:, 0] * nvec[1] + pa[:, 1]
        ids = list(range(len(obs_b))) if ids is None else ids
        q = [cur_q[i] for i in ids] if cars_w is not None else None
        if q:
            OWN[0] += sum(v is not None and not risk_lap[i] for i, v in zip(ids, q))
            OWN[1] += len(ids)
        rnd, ng = [], []
        out = choose(act, obs_b, sched(EPS_PTS, per_map(cfg, steps)), sched(BOLTZ, per_map(cfg, steps)), rng,
                     greedy=[greedy_lap[i] for i in ids], rnd=rnd, risk=[risk_lap[i] for i in ids], ng=ng,
                     tau_mode=tau_mode, gaps=GAPS if len(GAPS) < 200000 else None,
                     tau_frac=act_frac(cfg, steps), bursts=bursts, rows=ids, slides=slides, q=q)
        for i, r_, n_ in zip(ids, rnd, ng):
            lap_rnd[i] += int(r_)
            cur_ng[i] = n_
        return out

    def search_qfn(obs_b, value=True):
        """value: what the end of a try is worth; else only which action is better (picks)."""
        with torch.no_grad():
            x = torch.from_numpy(with_tau(obs_b, act_frac(cfg, int(ctr[0]))))
            return (act.q(x, k=ACT_GRID, grid=True) if value and tau_mode != "random32" else _act_q(act, x, 0.0, tau_mode)).numpy()

    def search_step(ents, rows):
        """Search cars' replies (i, nobs, r, done, info) -> their next message (one batched q forward)."""
        need = [e for e in ents if cur_q[e[0]] is None and srch.needs_q(e[0], e[3], e[4])]     # else the car sent its values
        q = dict(zip([e[0] for e in need], search_qfn(np.stack([e[1] for e in need]), value=False))) if need else {}
        h_mr = mr_len(cfg, int(ctr[0]))[0]
        for i, nobs, r, done, info in ents:
            if info.get("end") == "car restarted":
                srch.reset(i)
                tpend[i], pend[i], done = [], [], False
            msg = srch.next(i, nobs, q.get(i, cur_q[i]), r, done, info, search_qfn, end_code(info) if done else None, h_mr)
            rs = []
            if srch.try_ended(i):                       # a try ended (H steps or lap end): its windows to the replay
                flush(tpend[i], info.get("terminal_observation", nobs) if done else nobs,
                      end_code(info) if done else 0, rs)
                tpend[i] = []
            if isinstance(msg, dict):
                if "branch" in msg:                     # real windows end here, bootstrapping from the branch state
                    flush(pend[i], nobs, 0, rows)
                    pend[i] = []
                    seen[i] = seen[i][1:] + [set()]
                if "commit" in msg:
                    cur_act[i] = int(msg["commit"])
                    msg = {"commit": act_index(cur_act[i])}
                pool.send(i, msg)
            else:
                cur_act[i] = int(msg)
                pool.send(i, act_index(cur_act[i]))
            cur_ng[i] = srch.ng(i)
            rows += dedupe(i, rs)

    def dedupe(i, rs):
        """Rows of search tries whose first (obs, action) was already added in the last n_seen branches are dropped. Not
        the driven ones: the winner's first 0.5 s is there as a try too, but cut to 1-step returns (its inputs differ from
        the network's), and driven it teaches with full N-step returns."""
        out = []
        for row in rs:
            h = hash((row[0].tobytes(), row[1]))
            if not any(h in x for x in seen[i]):
                seen[i][-1].add(h)
                out.append(row)
        return out

    cur_obs, cur_act = list(pool.first_obs), [0] * n_env
    cur_q, OWN = [None] * n_env, [0, 0]                 # the cars' own action values; picks made with them, all picks
    if tau_mode == "grid8" and type(act) is IQNNet and ppo is None and not cfg.get("_iqn_mr_end"):
        cars_w, wver = npq.Weights(flat_size(act)), -1
        refresh_act()
        pool.share_net(range(n_env), cars_net(act, cars_w.shm.name, ACT_GRID, act_frac(cfg, 0)))
        T.say("IQN: the cars work out their own steering values (risk laps: still the main process).")
    reason = "stopped"
    log(k="start", cfg=T.redact(cfg))                   # no webhook / token in events.jsonl
    status("running")
    T.say(f"Training started: IQN, {n_env} cars (each drives on its own, no waiting), mini-race "
          f"{cfg['minirace_s']:.0f} s, reuse x{cfg['iqn_reuse']}, learner on {device.upper()} in its own process.")
    g0, dt = gamma_at(cfg, int(ctr[0])), cfg["ticks_per_step"] / 100.0
    hz = dt / max(1.0 - g0, 1e-9)
    if cfg.get("_iqn_horizon") == "minirace":
        T.say(f"IQN horizon: mini-race {cfg['minirace_s']:g} s (time-left input); its end is terminal, nothing after "
              f"it counts (Linesight); discount {g0:.4f} per step"
              + (f" -> 1 by {GAMMA[-1][0] * cfg["_sched_x"] / 1e6:g}M steps" if g0 < 1.0 else "")
              + f" (iqn_gamma_max {float(cfg.get('iqn_gamma_max', 0.999)):g} is not used with this horizon).")
        if cfg.get("_iqn_mr_end"):
            T.say(f"IQN horizon: mini-race grows from {cfg['minirace_s']:g} s to {cfg['_iqn_mr_end']:g} s between "
                  f"{MR_GROW[0] / 1e6:g}M and {MR_GROW[1] / 1e6:g}M steps (new runs; lets the AI see exit speed)")
    else:
        T.say(f"IQN horizon: mini-race {cfg['minirace_s']:g} s (time-left input), then the value of the next mini-race "
              f"(bootstrapped at its end); discount {g0:.4f} per step = ~{hz:.0f} s now"
              + (f", -> {gamma_at(cfg, 1e12):g} by {GAMMA[-1][0] / 1e6:g}M steps" if g0 < gamma_at(cfg, 1e12) else "")
              + f" (iqn_gamma_max {float(cfg.get('iqn_gamma_max', 0.999)):g}).")
    T.say("IQN learning rules: " + ", ".join(
        [f"horizon {cfg.get('_iqn_horizon')}", "n-step cut at random actions " + ("on" if cut else "off"),
         f"time-left sampling {cfg.get('_iqn_tleft')}",
         "exploitation laps from the spawn " + ("on" if spawn_g else "off")]) + " (kept in iqn.json per run).")
    if srch is not None:
        T.say(f"IQN search: cars {', '.join(str(i + 1) for i in sorted(SC))} search"
              + (" (after the warm start)" if ppo is not None else ""))
    s_on = srch is not None and ppo is None
    ids0 = [i for i in range(n_env) if not (s_on and i in SC)]
    a0 = policy(np.stack([cur_obs[i] for i in ids0]), int(ctr[0]), ids0)
    for i, ai in zip(ids0, a0):
        cur_act[i] = int(ai)
        pool.send(i, act_index(cur_act[i]))
    if s_on:
        search_step([(i, cur_obs[i], 0.0, False, {}) for i in sorted(SC)], [])
    last_log = last_chk = last_prof = time.time()
    T.freeze_guard(run_dir)
    mt = {"act": 0.0, "collect": 0.0, "wait": 0.0}
    ctr_p, st_p, ts_p = np.array(ctr[:]), np.array(stats[:]), np.array(tstat[:])
    learned_p = False                       # learner learned in the previous window (not refilling after a resume)
    laps_p = 0
    slow_warn_t = -1e9                                   # "learner is the limit" warning: at most every 30 min
    try:
        while True:
            T.watchdog()
            w0 = time.perf_counter()
            items = pool.poll(0.5) + pool.hung()
            w1 = time.perf_counter()
            rows, ents, n_real = [], [], len(items)
            s_on = srch is not None and ppo is None
            for i, nobs, r, done, info in items:
                cur_q[i] = info.pop("q", None)
                if s_on and i in SC:
                    kind, rs = srch.kind(i), []
                    if kind == "skip" or info.get("restored"):   # branch / restore reply: not a step
                        n_real -= 1
                    elif kind == "try" and info.get("end") != "car restarted":
                        collect(i, cur_obs[i], cur_act[i], nobs, r, done, info, rs, pq=tpend[i])
                        rows += dedupe(i, rs)
                    else:
                        collect(i, cur_obs[i], cur_act[i], nobs, r, done, info, rows)
                    ents.append((i, nobs, r, done, info))
                else:
                    collect(i, cur_obs[i], cur_act[i], nobs, r, done, info, rows)
                cur_obs[i] = nobs
            if items:
                refresh_act()
            if ents:
                search_step(ents, rows)
            if rows:
                with rlock:
                    for row in rows:
                        buf.add(*row)
            ctr[0] += n_real
            w2 = time.perf_counter()
            ids = [it[0] for it in items if not (s_on and it[0] in SC)]
            if ids:
                a = policy(np.stack([cur_obs[i] for i in ids]), int(ctr[0]), ids)
                for i, ai in zip(ids, a):
                    cur_act[i] = int(ai)
                    pool.send(i, act_index(cur_act[i]))
            w3 = time.perf_counter()
            mt["wait"] += w1 - w0
            mt["collect"] += w2 - w1
            mt["act"] += w3 - w2

            # --- tests, logging, profiling, stop ---
            now_t = time.time()
            if busy.value and now_t - test_t0 > test_limit:     # a test that long is a hung tester
                T.say(f"Champion test running for {test_limit / 60:.0f} min: restarting the tester")
                tester.terminate()
                start_tester()
            if C["since"] >= cfg["test_every_laps"] and not busy.value and C["full"]:
                busy.value = 1
                C["since"], test_t0 = 0, now_t
                C["tests"] += 1
                calm = avg is not None and C["tests"] % 2 == 0 and avg.n >= AVG_MIN
                inbox.put({"sd": avg.sd(act) if calm else {k: v.clone() for k, v in act.state_dict().items()}, "lap_n": C["laps"],
                           "steps": int(ctr[0]), "avg": calm})
            now = time.time()
            if now - last_log > 20 and stats[2] > 0:
                with wlock:
                    lm, qm = stats[0] / stats[2], stats[1] / stats[2]
                    stats[0] = stats[1] = stats[2] = 0.0
                log(k="upd", u=int(ctr[2]), steps=int(ctr[0]), v=qm, vl=lm, ent=sched(EPS_PTS, per_map(cfg, int(ctr[0]))), ev=0.0,
                    lr=round(lr_at(cfg.get("_iqn_learner"), per_map(cfg, int(ctr[0])), lr_hold(cfg, ctr)), 8),
                    speed=(int(ctr[0]) - steps0) * cfg["ticks_per_step"] / 100.0 / max(now - t0, 1e-6))
                if rb_steps:
                    log(k="rb", r={kk: round(vv / rb_steps, 5) for kk, vv in rb.items()})
                rb, rb_steps, last_log = {}, 0, now
            if now - last_prof > PROF_EVERY:
                wall = now - last_prof
                c, s_, ts = np.array(ctr[:]), np.array(stats[:]), np.array(tstat[:])
                dsteps = max(1, c[0] - ctr_p[0])
                lrn = {"ups": round((c[2] - ctr_p[2]) / wall, 1), "busy": round(100 * (s_[3] - st_p[3]) / wall),
                       "reuse": round((c[1] - ctr_p[1]) / dsteps, 1), "device": device}
                tst = {"n": int(ts[0] - ts_p[0]), "avg_s": round((ts[1] - ts_p[1]) / max(1, ts[0] - ts_p[0]), 1)}
                car = pool.take_prof()
                rec = T.prof_summary(car, wall, main={k: v for k, v in mt.items()}, learner=lrn, tester=tst,
                                     ticks=cfg["ticks_per_step"])
                rec["cars"] = n_env
                if cars_w is not None:
                    rec["own"], OWN[:] = round(100 * OWN[0] / max(OWN[1], 1)), (0, 0)
                rec["laps_h"] = round((C["laps"] - laps_p) * 3600.0 / wall)
                laps_p = C["laps"]
                log(**rec)
                gauge = gap_note(GAPS)
                GAPS.clear()
                load = gpuinfo.other_gpu_load() if device == "cuda" else None
                games = gpuinfo.game_on_gpu(load[1]) if load else []
                if games:
                    gauge += (f" Warning: {games[0]} is on the GPU: the learner gets slower. Close the game while "
                              "training.")
                T.say(T.prof_line(rec) + gauge)
                if g_share > 0:
                    T.say(f"  exploitation laps (no random actions): {GS['n']} in the last {wall / 60:.0f} min, "
                          f"{GS['fin'] / max(GS['n'], 1):.0%} finished"
                          + (f", best {GS['best'] / 1000:.3f} s, median {np.median(GS['ms']) / 1000:.3f} s"
                             if GS["best"] and not many else ""))     # many: times of different maps don't mix
                    GS.update(n=0, fin=0, best=None, ms=[])
                if r_share > 0:
                    T.say(f"  risk laps (best-half outcomes): {RS['n']} in the last {wall / 60:.0f} min, "
                          f"{RS['fin'] / max(RS['n'], 1):.0%} finished"
                          + (f", best {RS['best'] / 1000:.3f} s" if RS["best"] and not many else ""))
                    RS.update(n=0, fin=0, best=None)
                ss = srch.stats() if srch is not None else None
                if ss and ss["branches"]:
                    b = ss["branches"]
                    T.say(f"  search: {b} branches, winners greedy {ss['greedy'] / b:.0%} / kept {ss['kept'] / b:.0%} "
                          f"/ offset {ss['offset'] / b:.0%}, +{ss['gap']:.2f} over greedy; search laps {SS['n']}, "
                          f"{SS['fin'] / max(SS['n'], 1):.0%} finished"
                          + (f", best {SS['best'] / 1000:.3f} s" if SS["best"] and not many else ""))
                    SS.update(n=0, fin=0, best=None)
                tgt_r = float(cfg["iqn_reuse"])
                learning = c[2] > ctr_p[2]          # no updates in this or the last window: resume refill, no warning
                if (int(c[0]) > WARMUP and learning and learned_p and lrn["reuse"] < 0.8 * tgt_r
                        and now - slow_warn_t > 1800):  # learner is the limit
                    slow_warn_t = now
                    T.say(f"Warning: the learner is the limit: it reaches reuse x{lrn['reuse']:g} of x{tgt_r:g} "
                          f"(busy {lrn['busy']}%). More cars still add fresh laps; to match the target, lower Reuse "
                          f"(iqn_reuse) to about x{lrn['reuse']:g}, or close programs using the GPU.")
                mt = {k: 0.0 for k in mt}
                learned_p = learning
                ctr_p, st_p, ts_p, last_prof = c, s_, ts, now
            if now - last_chk > 2.0:
                last_chk = now
                for slug, w in watch.items():
                    mlog = partial(log, map=slug) if slug else log
                    T.about(slug)
                    w.ramp.update(mlog)
                    try:
                        w.sect.update(mlog)
                    except Exception as e:
                        T.say(f"Section tracking error: {str(e)[:100]}")
                    try:
                        w.curric.update(mlog)
                    except Exception as e:                     # file trouble must never stop training
                        T.say(f"Curriculum error: {str(e)[:100]}")
                T.about()
                if flat.on and ctr[6] != flat_net:                    # an older network drives: it relearns the same times, not flat
                    flat_net = int(ctr[6])
                    flat.laps.clear()
                    log(k="swap")
                hit = flat.check(int(ctr[0]), ctr[4], ctr[5])
                if hit:
                    ctr[5], ctr[4] = hit[1], hit[0]                    # the learner reads 4: the time first
                    T.say(hit[2])
                    log(k="lr", drop=hit[0], ms=hit[1])
                if not (ctr[4] and adapt.on):                         # smaller steps can't follow rewards that still move
                    adapt.update(T.read_json(run_dir / "best.json").get("champion_ms"), T.pb_ms_of(cfg, run_dir), log)
                if not learner.is_alive():
                    em = errq.get() if not errq.empty() else "unknown"
                    if T.is_low_memory(em):
                        raise T.LowMemory(T.LOW_MEM_MSG)
                    raise RuntimeError("IQN learner stopped: " + em)
                if not tester.is_alive():                             # tester died: start a new one
                    T.say("Champion tester stopped unexpectedly, restarting it")
                    start_tester()
                if (run_dir / "STOP").exists():
                    reason = "stopped by user"
                    break
                if cfg["time_limit_min"] and now - t0 > cfg["time_limit_min"] * 60:
                    reason = "time limit reached"
                    break
                champ, pb = T.read_json(run_dir / "best.json").get("champion_ms"), cfg["pb_seconds"]
                if cfg["stop_at_pb"] and pb and champ and champ <= pb * 1000:
                    reason = "reached your PB"
                    break
                status("running")
    except KeyboardInterrupt:
        reason = "stopped by user"
    except T.LowMemory:
        reason = "out of memory: raise Windows virtual memory or use fewer cars"
        raise
    except Exception as e:
        reason = f"crashed: {str(e)[:120]}"
        raise
    finally:
        stop_evt.set()                                    # learner saves latest.pt and exits
        learner.join(timeout=60)
        if learner.is_alive():
            learner.terminate()
        log(k="stop", reason=reason)
        status("stopped", reason)
        T.say("Stopped: " + reason)
        try:
            inbox.put(None)
            tester.join(timeout=20)
        except Exception:
            pass
        pool.close()
        if learner.exitcode == 0 and buf.n >= WARMUP and not (reason.startswith("out of memory") or T.is_low_memory(reason)):
            save_memory(buf, run_dir, replay_meta(cfg, run_dir, dim, n_act, ctr[0]))     # exitcode 0: not killed above
        buf.close()
        if cars_w is not None:
            cars_w.close()
        try:
            import lossmap
            for _, md in by_slug.values():
                lossmap.write_report(md)
        except Exception as e:
            T.say(f"Loss map not written: {str(e)[:100]}")


def drive(cfg):
    """Play champion for IQN: the same best-of-N lap the champion test kept (same weights + same seed).
    No champion yet: one greedy lap of latest.pt -> latest_play.txt (also when it does not finish)."""
    run_dir = brain = cfgmod.run_dir(cfg)                  # brain: where the network is (one for all maps in a base run)
    cfg = layout_cfg(cfg, run_dir, quiet=True)
    if cfg["algo"] == "iqn2":
        cfg = iqn2_rules(cfg)
    if cfg["run_type"] == "base":
        cfg = cfgmod.map_cfg(cfg, cfgmod.play_entry(cfg))
        run_dir = brain / "maps" / cfg["_slug"]
        if not run_dir.exists():                          # made when training starts, after the map's first drive
            raise SystemExit(f"Not trained on {cfg['map']} yet: press Start, or use Try a new map.")
        T.say(f"Map: {cfg['map']}")
    env = T.TMEnv(cfg, run_dir, shorten=False, role="play")
    res = T.replay_champion(cfg, run_dir, env)            # exact: the test's own lap
    if res is not None:
        T.write_json(run_dir / "play_result.json", res)
        env.close()
        return
    champ = (run_dir / "champion.pt").exists()
    if champ:
        T.say("No recorded champion lap (champion_actions.json): driving the champion network instead.")
        meta = T.read_json(brain / "iqn.json")
        net = make_net(meta.get("net"), meta["n_in"], meta["n_act"])
        load_net(net, torch.load(run_dir / "champion.pt", map_location="cpu"))
        sd, steps = T.read_json(run_dir / "best.json").get("champion_seed"), 1e12
        T.say("Driving the champion (simulated in the background; load play.txt in TICK to watch) ...")
    elif (brain / "latest.pt").exists():              # no champion yet: watch what the cars drive now, no random actions
        sd, (_, net, steps) = None, load_driver(cfg, brain)
        T.say(f"No champion yet: driving latest.pt ({steps:,} steps) without random actions ...")
    else:
        T.say("No champion and no latest.pt yet: nothing to drive.")
        env.close()
        return
    info = run_lap(env, net, cfg, sd, steps)
    if not champ:                                     # inputs even when it does not finish; no play.txt / play_result.json
        out = run_dir / "latest_play.txt"
        T.InputText.write(str(out), env.g.export().actions)
        how = "finished" if info["finished"] else f"ended '{info['end']}'"
        T.say(f"Latest net lap {how} after checkpoint {info.get('cp', 0)} at x={info.get('x')} z={info.get('z')}, "
              f"{info['race_ms'] / 1000:.2f} s -> {out}")
        env.close()
        return
    res = {"t": time.time(), "finished": bool(info["finished"]), "end": info["end"], "ms": None, "file": None}
    if info["finished"]:
        rec = env.g.export()
        T.InputText.write(str(run_dir / "play.txt"), rec.actions)
        res.update(ms=int(rec.finish_ms), file=str(run_dir / "play.txt"))
        T.say(f"Champion play finished in {rec.finish_ms / 1000:.3f} s -> {run_dir / 'play.txt'}")
    else:
        T.say(f"Champion play: no finish ({info['end']})")
    T.write_json(run_dir / "play_result.json", res)
    env.close()
