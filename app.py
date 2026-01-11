import math, random
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from fastapi import FastAPI, Body
from fastapi.middleware.cors import CORSMiddleware

# ---------------- Config ----------------
WAREHOUSE_W, WAREHOUSE_H = 30, 20
FRAMES = 150
FPS = 5

CHANNELS = [1, 2, 3]
C = len(CHANNELS)
CH_TO_IDX = {ch: i for i, ch in enumerate(CHANNELS)}

AP_SPEC = [
    ("AP-A", (5, 5), 1),
    ("AP-B", (25, 5), 2),
    ("AP-C", (15, 15), 3),
]


BETA = 0.6     
TAU = 0.05     
DWELL = 12    


TX_DBM = -30.0
PATH_N = 2.2
RSSI_CLIP = (-90.0, -30.0)


I_COEFF = 8.0  
I_D0 = 8.0     


ONLINE_UPDATES_PER_FRAME = 4
JITTER_POS = 1.0

# -------------- Helpers --------------
@dataclass
class AP:
    apId: str
    coordinate: Tuple[float, float]

@dataclass
class Robot:
    robotId: str
    channel: int
    coordinate: Tuple[float, float]
    rssiByChannel: Optional[Dict[int, float]] = None

def dist(a, b): return math.hypot(a[0] - b[0], a[1] - b[1])
def clamp(v, lo, hi): return max(lo, min(hi, v))
def norm_from_dbm(dbm, lo=RSSI_CLIP[0], hi=RSSI_CLIP[1]):
    return (clamp(dbm, lo, hi) - lo) / (hi - lo + 1e-8)

def estimate_dbm_to_nearest_ap(coord: Tuple[float, float]):
    best_dbm = -1e9
    best_ch = None
    for apId, (ax, ay), ch in AP_SPEC:
        d = dist(coord, (ax, ay))
        dbm = TX_DBM - 10.0 * PATH_N * math.log10(d + 1.0)
        if dbm > best_dbm:
            best_dbm = dbm
            best_ch = ch
    return best_dbm, best_ch

# -------------- Environment --------------
class ChannelEnv:
    def __init__(self, aps: List[AP], channels: List[int], seed=42):
        self.aps = aps               
        self.channels = channels
        self.C = len(channels)
        self.ch_to_idx = {ch: i for i, ch in enumerate(channels)}
        self.rng = random.Random(seed)

        self.obs_dim = 2 + self.C + self.C + self.C + self.C

        self.robots: List[Robot] = []
        self.order = []
        self.ptr = 0
        self.assigned: Dict[int, int] = {}
        self.base_q: Dict[int, np.ndarray] = {}
        self.prev_u = 0.0

    def _base_q_vec(self, r: Robot) -> np.ndarray:
        best_dbm, best_ch = estimate_dbm_to_nearest_ap(r.coordinate)
        base_dbm_vec = []
        for ch in self.channels:
            penalty = 1.5 * abs(ch - best_ch)  
            base_dbm_vec.append(best_dbm - penalty)
        base_q = np.array([norm_from_dbm(dbm) for dbm in base_dbm_vec], dtype=np.float32)
        return base_q

    def _effective_q_for(self, i: int, ch_idx: int, assigned: Dict[int, int]) -> float:
        base_q_i = float(self.base_q[i][ch_idx])
        lo, hi = RSSI_CLIP
        base_dbm = base_q_i * (hi - lo) + lo

        loss_dbm = 0.0
        for j, cj in assigned.items():
            if j == i or cj != ch_idx:
                continue
            dij = dist(self.robots[i].coordinate, self.robots[j].coordinate)
            loss_dbm += I_COEFF * math.exp(-dij / I_D0)

        eff_dbm = base_dbm - loss_dbm
        eff_q = norm_from_dbm(eff_dbm)
        return eff_q

    def _U(self, assigned: Dict[int, int]) -> float:
        u = 0.0
        for i, ch_idx in assigned.items():
            u += self._effective_q_for(i, ch_idx, assigned)
        for i, ch_idx in assigned.items():
            cur_idx = self.ch_to_idx.get(self.robots[i].channel, None)
            if cur_idx is not None and cur_idx != ch_idx:
                u -= BETA
        return u

    def reset(self, robots: List[Robot]):
        self.robots = robots[:]
        self.order = list(range(len(self.robots)))
        self.rng.shuffle(self.order)
        self.ptr = 0
        self.assigned = {}
        self.prev_u = 0.0
        self.base_q = {i: self._base_q_vec(self.robots[i]) for i in range(len(self.robots))}
        return self._obs()

    def _obs(self) -> np.ndarray:
        if self.ptr >= len(self.order):
            return np.zeros(self.obs_dim, dtype=np.float32)
        idx = self.order[self.ptr]
        r = self.robots[idx]
        x, y = r.coordinate
        q = self.base_q[idx]
        curr = np.zeros(self.C, dtype=np.float32)
        cur_idx = self.ch_to_idx.get(r.channel, None)
        if cur_idx is not None:
            curr[cur_idx] = 1.0

        hist = np.zeros(self.C, dtype=np.float32)
        meanq = np.zeros(self.C, dtype=np.float32)
        if len(self.assigned) > 0:
            counts = np.zeros(self.C, dtype=np.float32)
            for i, ch_idx in self.assigned.items():
                eff_q = self._effective_q_for(i, ch_idx, self.assigned)
                hist[ch_idx] += 1.0
                meanq[ch_idx] += eff_q
                counts[ch_idx] += 1.0
            hist /= float(len(self.assigned))
            for c in range(self.C):
                if counts[c] > 0:
                    meanq[c] /= counts[c]

        return np.concatenate([np.array([x, y], dtype=np.float32), q, curr, hist, meanq]).astype(np.float32)

    def step(self, action_idx: int):
        idx = self.order[self.ptr]
        self.assigned[idx] = action_idx
        new_u = self._U(self.assigned)
        r = new_u - self.prev_u
        self.prev_u = new_u
        self.ptr += 1
        done = self.ptr >= len(self.order)
        return self._obs(), float(r), bool(done), {}

    def finalize(self):
        mapping = {self.robots[i].robotId: self.channels[ch_idx] for i, ch_idx in self.assigned.items()}
        util = self._U(self.assigned)

        inter_idx = 0.0
        keys = list(self.assigned.keys())
        for a in range(len(keys)):
            for b in range(a + 1, len(keys)):
                i, j = keys[a], keys[b]
                if self.assigned[i] == self.assigned[j]:
                    d_ij = dist(self.robots[i].coordinate, self.robots[j].coordinate)
                    inter_idx += math.exp(-d_ij / I_D0)

        robots_metrics = []
        for i, r in enumerate(self.robots):
            eff_q = {}
            for ch_idx, ch in enumerate(self.channels):
                assigned_tmp = dict(self.assigned)
                assigned_tmp[i] = ch_idx
                base_eff = self._effective_q_for(i, ch_idx, assigned_tmp)
                eff_q[int(ch)] = float(base_eff)
            robots_metrics.append({
                "robotId": r.robotId,
                "coordinate": [r.coordinate[0], r.coordinate[1]],
                "currentChannel": r.channel,
                "assignedChannel": mapping.get(r.robotId, r.channel),
                "qualityEff": eff_q
            })
        return mapping, {"utility": util, "interference_index": inter_idx}, robots_metrics

# --------------- PPO core ---------------
class ActorCritic(nn.Module):
    def __init__(self, obs, act, hid=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs, hid), nn.ReLU(),
            nn.Linear(hid, hid), nn.ReLU()
        )
        self.pi = nn.Linear(hid, act)
        self.v = nn.Linear(hid, 1)

    def forward(self, x):
        z = self.net(x)
        return self.pi(z), self.v(z).squeeze(-1)

class PPO:
    def __init__(self, obs, act, lr=3e-4, clip=0.2, vf=0.5, ent=0.01, iters=6, batch=64, device="cpu"):
        self.ac = ActorCritic(obs, act).to(device)
        self.opt = optim.Adam(self.ac.parameters(), lr=lr)
        self.clip = clip; self.vf = vf; self.ent = ent
        self.iters = iters; self.batch = batch; self.device = device

    def _dist(self, logits):
        return torch.distributions.Categorical(logits=logits)

    def act(self, obs_np):
        with torch.no_grad():
            x = torch.from_numpy(obs_np).float().unsqueeze(0).to(self.device)
            lo, v = self.ac(x)
            d = self._dist(lo); a = d.sample()
            return int(a.item()), float(d.log_prob(a).item()), float(v.item())

    def act_greedy(self, obs_np):
        with torch.no_grad():
            x = torch.from_numpy(obs_np).float().unsqueeze(0).to(self.device)
            lo, v = self.ac(x)
            a = torch.argmax(lo, dim=-1)
            return int(a.item()), float(v.item())

    def train_batch(self, batch):
        obs = torch.from_numpy(batch["obs"]).float().to(self.device)
        act = torch.from_numpy(batch["act"]).long().to(self.device)
        adv = torch.from_numpy(batch["adv"]).float().to(self.device)
        ret = torch.from_numpy(batch["ret"]).float().to(self.device)
        logp_old = torch.from_numpy(batch["logp_old"]).float().to(self.device)

        N = obs.size(0); idx = np.arange(N)
        for _ in range(self.iters):
            np.random.shuffle(idx)
            for s in range(0, N, self.batch):
                mb = idx[s:s+self.batch]
                lo, v = self.ac(obs[mb])
                d = self._dist(lo)
                logp = d.log_prob(act[mb])

                ratio = torch.exp(logp - logp_old[mb])
                uncl = ratio * adv[mb]
                clp = torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * adv[mb]
                pol = -torch.mean(torch.min(uncl, clp))
                vloss = torch.mean((ret[mb] - v)**2)
                entropy = torch.mean(d.entropy())
                loss = pol + self.vf * vloss - self.ent * entropy

                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.ac.parameters(), 0.5)
                self.opt.step()

def run_episode(env: ChannelEnv, ppo: PPO, robots: List[Robot], gamma=0.99, lam=0.95):
    obs_buf, act_buf, rew_buf, val_buf, logp_buf = [], [], [], [], []
    obs = env.reset(robots); done = False
    while not done:
        a, logp, v = ppo.act(obs)
        nxt, r, done, _ = env.step(a)
        obs_buf.append(obs); act_buf.append(a); rew_buf.append(r); val_buf.append(v); logp_buf.append(logp)
        obs = nxt

    vals = np.array(val_buf + [0.0], dtype=np.float32)
    rews = np.array(rew_buf, dtype=np.float32)
    adv = np.zeros_like(rews); gae = 0.0
    for t in reversed(range(len(rews))):
        delta = rews[t] + gamma * vals[t + 1] - vals[t]
        gae = delta + gamma * lam * gae
        adv[t] = gae
    ret = adv + np.array(val_buf, dtype=np.float32)

    return {
        "obs": np.array(obs_buf, dtype=np.float32),
        "act": np.array(act_buf, dtype=np.int64),
        "adv": (adv - adv.mean()) / (adv.std() + 1e-8),
        "ret": ret.astype(np.float32),
        "logp_old": np.array(logp_buf, dtype=np.float32),
    }, env.prev_u

def ppo_allocate_greedy(env: ChannelEnv, ppo: PPO, robots: List[Robot]):
    env.reset(robots); done = False
    while not done:
        obs = env._obs()
        a, _v = ppo.act_greedy(obs)
        _, _, done, _ = env.step(a)
    return env.finalize()

# -------------- Simulation dataset --------------
def generate_aps() -> List[AP]:
    return [AP(apId, coord) for (apId, coord, _ch) in AP_SPEC]

def loop_path(rect, phase=0.0):
    x0, y0, w, h = rect; perim = 2*w + 2*h
    def at(t_norm: float):
        d = (t_norm + phase) % 1.0; p = d * perim
        if p < w: return (x0 + p, y0)
        p -= w
        if p < h: return (x0 + w, y0 + p)
        p -= h
        if p < w: return (x0 + w - p, y0 + h)
        p -= w
        return (x0, y0 + h - p)
    return at

def generate_frames(T=FRAMES):
    loops = [
        loop_path((2, 2, 10, 6), 0.00),
        loop_path((12, 2, 10, 6), 0.20),
        loop_path((8, 10, 12, 6), 0.40),
        loop_path((3, 12, 8, 5), 0.60),
        loop_path((18, 8, 8, 6), 0.80),
    ]
    init_channels = [1, 2, 3, 1, 2]
    ids = ["01", "02", "03", "04", "05"]
    frames = []
    for t in range(T):
        tn = (t % T) / float(T)
        robotList = []
        for i in range(5):
            x, y = loops[i](tn)
            robotList.append({"robotId": ids[i], "channel": init_channels[i], "coordinate": [round(x, 2), round(y, 2)]})
        frames.append({"t": t, "robotList": robotList})
    return frames

# ---------------- FastAPI app ----------------
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"]
)

APS = generate_aps()
ENV = ChannelEnv(APS, CHANNELS, seed=42)
PPO_AGENT = None

@app.on_event("startup")
def warmup_train():
    global PPO_AGENT
    PPO_AGENT = PPO(ENV.obs_dim, len(CHANNELS), device="cpu")
    frames = generate_frames()
    rng = random.Random(123)
    episodes = []
    for _ in range(32):
        f = rng.choice(frames)
        robots = [Robot(r["robotId"], r["channel"], (r["coordinate"][0], r["coordinate"][1])) for r in f["robotList"]]
        jitter = []
        for rr in robots:
            jx = (rng.random() - 0.5) * JITTER_POS
            jy = (rng.random() - 0.5) * JITTER_POS
            jch = random.choice(CHANNELS)
            jitter.append(Robot(rr.robotId, jch, (rr.coordinate[0] + jx, rr.coordinate[1] + jy)))
        batch, _ = run_episode(ENV, PPO_AGENT, jitter)
        episodes.append(batch)
    cat = lambda k: np.concatenate([b[k] for b in episodes], axis=0)
    big = {k: cat(k) for k in ["obs", "act", "adv", "ret", "logp_old"]}
    PPO_AGENT.train_batch(big)

@app.get("/simulate")
def simulate():
    seed = 20251112
    return {
        "fps": FPS,
        "bounds": {"w": WAREHOUSE_W, "h": WAREHOUSE_H},
        "channels": CHANNELS,
        "apList": [{"apId": apId, "coordinate": [xy[0], xy[1]], "channel": ch} for (apId, xy, ch) in AP_SPEC],
        "frames": generate_frames(),
        "seed": seed
    }

# ---------- Baselines ----------
def assign_random(env: ChannelEnv, robots):
    env.reset(robots)
    assigned = {}
    for i in range(len(robots)):
        ch_idx = random.randrange(len(CHANNELS))
        assigned[i] = ch_idx
    env.assigned = assigned
    return env.finalize()

def assign_greedy_base(env: ChannelEnv, robots):
    env.reset(robots)
    assigned = {}
    for i in range(len(robots)):
        q = env.base_q[i]
        ch_idx = int(np.argmax(q))
        assigned[i] = ch_idx
    env.assigned = assigned
    return env.finalize()

@app.post("/allocate_random")
def allocate_random(payload: dict = Body(...)):
    out = []
    prev_map = {}
    for f in payload["frames"]:
        robots = [Robot(r["robotId"], prev_map.get(r["robotId"], r["channel"]),
                        (r["coordinate"][0], r["coordinate"][1])) for r in f["robotList"]]
        mapping, metrics, robots_metrics = assign_random(ENV, robots)
        for rid, ch in mapping.items():
            prev_map[rid] = ch
        out.append({"t": f["t"], "mapping": mapping, "metrics": metrics, "robots": robots_metrics})
    return {"frames": out}

@app.post("/allocate_greedy_base")
def allocate_greedy_base_seq(payload: dict = Body(...)):
    out = []; prev_map = {}
    for f in payload["frames"]:
        robots = [Robot(r["robotId"], prev_map.get(r["robotId"], r["channel"]),
                        (r["coordinate"][0], r["coordinate"][1])) for r in f["robotList"]]
        mapping, metrics, robots_metrics = assign_greedy_base(ENV, robots)
        for rid, ch in mapping.items():
            prev_map[rid] = ch
        out.append({"t": f["t"], "mapping": mapping, "metrics": metrics, "robots": robots_metrics})
    return {"frames": out}

@app.post("/allocate_sequence")
def allocate_sequence(payload: dict = Body(...)):
    assert PPO_AGENT is not None, "Model not trained"
    frames_in = payload["frames"]
    out = []; prev_map: Dict[str, int] = {}; last_sw: Dict[str, int] = {}
    rng = random.Random(456)

    for f in frames_in:
        t = f["t"]
        robots_base = [Robot(r["robotId"], prev_map.get(r["robotId"], r["channel"]),
                             (r["coordinate"][0], r["coordinate"][1])) for r in f["robotList"]]

        episodes = []
        for _ in range(ONLINE_UPDATES_PER_FRAME):
            jitter = []
            for rr in robots_base:
                jx = (rng.random() - 0.5) * JITTER_POS
                jy = (rng.random() - 0.5) * JITTER_POS
                jch = random.choice(CHANNELS) if rng.random() < 0.5 else rr.channel
                jitter.append(Robot(rr.robotId, jch, (rr.coordinate[0] + jx, rr.coordinate[1] + jy)))
            batch, _ = run_episode(ENV, PPO_AGENT, jitter)
            episodes.append(batch)
        if episodes:
            cat = lambda k: np.concatenate([b[k] for b in episodes], axis=0)
            big = {k: cat(k) for k in ["obs", "act", "adv", "ret", "logp_old"]}
            PPO_AGENT.train_batch(big)

        robots_cur = [Robot(r["robotId"], prev_map.get(r["robotId"], r["channel"]),
                            (r["coordinate"][0], r["coordinate"][1])) for r in f["robotList"]]
        mapping, metrics, robots_metrics = ppo_allocate_greedy(ENV, PPO_AGENT, robots_cur)


        adjusted = dict(mapping)
        by_id = {rm["robotId"]: rm for rm in robots_metrics}
        for rid, prop_ch in mapping.items():
            cur_ch = prev_map.get(rid, by_id[rid]["currentChannel"])
            if prop_ch == cur_ch:
                continue
            last = last_sw.get(rid, -10**9)
            dwell_ok = (t - last) >= DWELL
            q_eff = by_id[rid]["qualityEff"]
            q_cur = q_eff.get(int(cur_ch), 0.0)
            q_new = q_eff.get(int(prop_ch), 0.0)
            if not (dwell_ok and (q_new - q_cur) >= TAU):
                adjusted[rid] = cur_ch

        for rid in adjusted:
            if adjusted[rid] != prev_map.get(rid, by_id[rid]["currentChannel"]):
                last_sw[rid] = t
            prev_map[rid] = adjusted[rid]

        robots_final = [Robot(r["robotId"], prev_map[r["robotId"]],
                              (r["coordinate"][0], r["coordinate"][1])) for r in f["robotList"]]
        ENV.reset(robots_final)
        ENV.assigned = {i: CH_TO_IDX[prev_map[robots_final[i].robotId]] for i in range(len(robots_final))}
        _, metrics2, robots_metrics2 = ENV.finalize()

        out.append({"t": t, "mapping": adjusted, "metrics": metrics2, "robots": robots_metrics2})

    return {"frames": out}
