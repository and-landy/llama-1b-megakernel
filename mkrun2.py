"""Host side for the v2 megakernel (mk2.cu / libmk2*.so) via ctypes.

Layout per SM per layer: [QKV rows a_n x 4KB][O-proj rows b_n x 512B (group cols)][gate/up interleaved 2c_n x 4KB]
[down-proj: 32 column blocks of (c_n x 64) bf16]; after all layers: [LM rows v_n x 4KB].
"""
import ctypes
import os

import numpy as np
import torch

MODEL = "unsloth/Llama-3.2-1B-Instruct"
H, I, L, NH, NKV, HD, V = 2048, 8192, 16, 32, 8, 64, 128256
PERM64 = torch.stack([torch.arange(32), torch.arange(32) + 32], 1).flatten()


DIE_PAGES = 400


class Params(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in [
        "streams", "meta", "embed", "attn_norm", "mlp_norm", "final_norm", "rope_cos", "rope_sin",
        "kcache", "vcache", "qbuf", "Mp", "M", "dB", "dC", "cnt", "lm_val", "lm_idx", "tokens", "logits",
        "dbg", "tim", "smap", "stat"]] + [
        ("pos0", ctypes.c_int), ("ntok", ctypes.c_int), ("maxlen", ctypes.c_int), ("nsm", ctypes.c_int),
        ("eps", ctypes.c_float), ("attn_scale", ctypes.c_float), ("vocab", ctypes.c_int), ("pad", ctypes.c_int),
        ("cpg", ctypes.c_void_p), ("smdie", ctypes.c_void_p), ("vtab", ctypes.c_void_p),
        ("pool_w", ctypes.c_void_p), ("pool_row0", ctypes.c_int), ("pool_units", ctypes.c_int),
        ("ll", ctypes.c_void_p)]


def wsplit(n, weights, unit=1):
    units = n // unit
    assert units * unit == n
    w = np.asarray(weights, dtype=np.float64)
    cum = np.concatenate([[0.0], np.cumsum(w)]) / w.sum()
    b = np.round(cum * units).astype(np.int64)
    b[0], b[-1] = 0, units
    return [int(unit * x) for x in b]


def split(n, parts, unit=1):
    return wsplit(n, np.ones(parts), unit)


class MegaKernel:
    def __init__(self, model, lib="libmk2.so", nsm=148, maxlen=4096, max_ntok=4096, device="cuda", balance=True,
                 rebalance_iters=0, stats_lib=None):
        self.lib = ctypes.CDLL(os.path.abspath(lib))
        if stats_lib is None:
            cand = lib.replace(".so", "_stats.so")
            stats_lib = cand if os.path.exists(cand) else None
        self.lib_stats = ctypes.CDLL(os.path.abspath(stats_lib)) if stats_lib else self.lib
        assert self.lib.mk_sizeof_params() == ctypes.sizeof(Params), (self.lib.mk_sizeof_params(), ctypes.sizeof(Params))
        assert self.lib.mk_sizeof_meta() == 64
        self.layout = self.lib.mk_layout_version()
        try:
            self.head1 = bool(self.lib.mk_head1())
        except AttributeError:
            self.head1 = False
        assert self.layout in (2, 5)
        self.nsm, self.maxlen, self.dev = nsm, maxlen, device
        self.model = model
        self.eps = model.config.rms_norm_eps
        self.speed = None
        self.smap_t = None
        if balance:
            self._probe()
        w = self.speed if self.speed is not None else np.ones(nsm)
        self.wc, self.wv = w.copy(), w.copy()
        self._prep_weights()
        self._build()
        self._alloc(max_ntok)
        self.cpg_t = self.smdie_t = self.vtab_t = None
        if hasattr(self.lib, "mk_die2") and self.lib.mk_die2():
            self._die_probe()
        self.attn_scale = HD ** -0.5
        for _ in range(rebalance_iters):
            self.rebalance()

    # ------------------------------------------------------------------ calibration
    def _probe(self):
        nsm, nch = self.nsm, 300
        buf = torch.empty(nsm * nch * 12288, dtype=torch.uint8, device=self.dev)
        out = torch.zeros(nsm, dtype=torch.int64, device=self.dev)
        acc = {}
        for it in range(8):
            self.lib.mk_probe(ctypes.c_void_p(buf.data_ptr()), nch, nsm, ctypes.c_void_p(out.data_ptr()),
                              ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
            torch.cuda.synchronize()
            if it >= 2:
                for v in out.tolist():
                    acc.setdefault(v & 255, []).append((v >> 8) / 1e3)
        assert len(acc) == nsm, f"expected {nsm} distinct smids, got {len(acc)}"
        self.smids = sorted(acc)
        times = np.array([np.median(acc[s]) for s in self.smids])
        self.speed = (1.0 / times) / (1.0 / times).mean()
        self.probe_times = times
        smap = np.full(256, -1, dtype=np.int32)
        for i, s in enumerate(self.smids):
            smap[s] = i
        self.smap_t = torch.from_numpy(smap).to(self.dev)

    def rebalance(self, ntok=48, damp=1.0):
        """Measure per-SM time in the MLP stage and LM head inside the real kernel; reweight those splits."""
        self.stat = torch.zeros(self.nsm * 4, dtype=torch.int64, device=self.dev)
        tok0 = self.tokens[0].item()
        self.tokens[0] = 9906
        p = self.params(64, ntok)
        for _ in range(2):
            self.launch(p, lib=self.lib_stats)
        torch.cuda.synchronize()
        st = self.stat.view(self.nsm, 4).cpu().double().numpy()
        assert st[:, 0].max() > 0, "stats lib not built with -DSTATS"
        self.stat = None
        tc, tl = st[:, 0], st[:, 1]
        cn = np.diff(self.c_b).astype(np.float64)
        vn = np.diff(self.v_b).astype(np.float64)
        # stage time ~ fixed + work/rate ; estimate rate from proportional model on the varying part
        rc = cn / np.maximum(tc - tc.min() * 0.5, 1.0)
        rv = vn / np.maximum(tl, 1.0)
        self.wc = self.wc ** (1 - damp) * (rc / rc.mean()) ** damp
        self.wv = self.wv ** (1 - damp) * (rv / rv.mean()) ** damp
        before = (tc.max() / ntok / 16, tc.mean() / ntok / 16, tl.max() / ntok, tl.mean() / ntok)
        self._build()
        self.tokens[0] = tok0
        return before

    # ------------------------------------------------------------------ layout
    def _prep_weights(self):
        bf = torch.bfloat16
        lay = self.model.model.layers
        with torch.no_grad():
            self.per_layer = []
            for l in range(L):
                at, ml = lay[l].self_attn, lay[l].mlp
                wq = at.q_proj.weight.view(NH, HD, H)[:, PERM64].reshape(NH * HD, H)
                wk = at.k_proj.weight.view(NKV, HD, H)[:, PERM64].reshape(NKV * HD, H)
                qkv = torch.cat([wq, wk, at.v_proj.weight], 0).to(bf).contiguous()
                if self.layout == 5:
                    blocks = []
                    for g in range(NKV):
                        blocks += [qkv[256 * g:256 * (g + 1)], qkv[2048 + 64 * g:2048 + 64 * (g + 1)],
                                   qkv[2560 + 64 * g:2560 + 64 * (g + 1)]]
                    qkv = torch.cat(blocks, 0).contiguous()
                self.per_layer.append((qkv, at.o_proj.weight.to(bf), ml.gate_proj.weight.to(bf),
                                       ml.up_proj.weight.to(bf), ml.down_proj.weight.to(bf)))
            self.lm = self.model.lm_head.weight.to(bf)
            m = self.model.model
            self.embed = m.embed_tokens.weight.to(bf).contiguous()
            self.attn_norm = torch.stack([lay[l].input_layernorm.weight for l in range(L)]).to(bf).contiguous()
            self.mlp_norm = torch.stack([lay[l].post_attention_layernorm.weight for l in range(L)]).to(bf).contiguous()
            self.final_norm = m.norm.weight.to(bf).contiguous()
            inv_freq = m.rotary_emb.inv_freq.float().to(self.dev)
            pos = torch.arange(self.maxlen, device=self.dev, dtype=torch.float32)
            fr = pos[:, None] * inv_freq[None, :]
            self.rope_cos = fr.cos().contiguous()
            self.rope_sin = fr.sin().contiguous()
            assert getattr(m.rotary_emb, "attention_scaling", 1.0) == 1.0

    def _build(self):
        nsm, bf = self.nsm, torch.bfloat16
        ngrp = NH if self.head1 else NKV
        grp = [s * ngrp // nsm for s in range(nsm)]
        if self.layout == 5:  # A rows of group g are computed by the SMs of group g
            a_b = [0] * (nsm + 1)
            for g in range(NKV):
                sms = [s for s in range(nsm) if grp[s] == g]
                bb = split(384, len(sms), 2)
                for i, s in enumerate(sms):
                    a_b[s] = 384 * g + bb[i]
            a_b[nsm] = 3072
        else:
            a_b = split(3072, nsm, 2)
        b_info = []
        for g in range(ngrp):
            sms = [s for s in range(nsm) if grp[s] == g]
            bb = split(H, len(sms), 8)
            for i, s in enumerate(sms):
                b_info.append((s, g, bb[i], bb[i + 1] - bb[i]))
        b_info.sort()
        for _ in range(50):  # cap per-SM MLP slice (down-proj chunk must fit a ring slot)
            c_b = wsplit(I, self.wc)
            cn = np.diff(c_b)
            cap = int(os.environ.get("MK_CAP", "70"))
            if cn.max() <= cap:
                break
            self.wc = np.where(cn > cap, self.wc * cap / cn, self.wc)
        self.pool = 0
        if hasattr(self.lib, "mk_lmsteal") and self.lib.mk_lmsteal():
            self.pool = int(os.environ.get("MK_POOL", "4096"))
        v_b = wsplit(V - self.pool, self.wv, 2)
        m_b = split(H, nsm)
        self.c_b, self.v_b = c_b, v_b
        meta = np.zeros(nsm, dtype=[("i", "<i4", 12), ("off", "<i8"), ("bytes", "<i8")])
        sizes = []
        for s in range(nsm):
            a_n = a_b[s + 1] - a_b[s]
            _, g, b0, b_n = b_info[s]
            c_n = c_b[s + 1] - c_b[s]
            v_n = v_b[s + 1] - v_b[s]
            assert c_n <= int(os.environ.get("MK_CAP", "70")) + 2 and m_b[s + 1] - m_b[s] <= 16 and a_n % 2 == 0, (c_n,)
            sizes.append(L * (a_n * 4096 + b_n * (128 if self.head1 else 512) + c_n * 12288) + v_n * 4096)
            gsms = [x for x in range(nsm) if grp[x] == g]
            meta["i"][s] = [a_b[s], a_n, g, b0, b_n, c_b[s], c_n, v_b[s], v_n, m_b[s], m_b[s + 1] - m_b[s],
                            (gsms.index(s) << 8) | len(gsms)]
        offs = np.zeros(nsm, dtype=np.int64)
        tot = 0
        for s in range(nsm):
            offs[s] = tot
            tot += (sizes[s] + 1023) // 1024 * 1024
        meta["off"] = offs
        meta["bytes"] = sizes
        self.meta_np = meta
        self.meta = torch.from_numpy(meta.view(np.uint8).copy()).to(self.dev)
        self.stream_bytes_total = sum(sizes)
        with torch.no_grad():
            self.streams = None
            torch.cuda.empty_cache()
            streams = torch.empty(tot, dtype=torch.uint8, device=self.dev)
            for s in range(nsm):
                a0, a_n, g, b0, b_n, c0, c_n, v0, v_n = [int(x) for x in meta["i"][s][:9]]
                o = int(offs[s])

                def put(t):
                    nonlocal o
                    t = t.contiguous()
                    nb = t.numel() * 2
                    streams[o:o + nb].view(bf).copy_(t.reshape(-1))
                    o += nb

                for l in range(L):
                    qkv, wo, wg, wu, wd = self.per_layer[l]
                    put(qkv[a0:a0 + a_n])
                    put(wo[b0:b0 + b_n, g * 64:(g + 1) * 64] if self.head1 else wo[b0:b0 + b_n, g * 256:(g + 1) * 256])
                    put(torch.stack([wg[c0:c0 + c_n], wu[c0:c0 + c_n]], 1).reshape(2 * c_n, H))
                    put(wd[:, c0:c0 + c_n].t().reshape(c_n, 32, 64).permute(1, 0, 2))
                put(self.lm[v0:v0 + v_n])
                assert o - int(offs[s]) == sizes[s]
            self.streams = streams

    def _alloc(self, max_ntok):
        f32 = dict(dtype=torch.float32, device=self.dev)
        bf = torch.bfloat16
        self.kcache = torch.zeros(L, NKV, self.maxlen, HD, dtype=bf, device=self.dev)
        self.vcache = torch.zeros(L, NKV, self.maxlen, HD, dtype=bf, device=self.dev)
        self.qbuf = torch.zeros(3072, **f32)
        self.apart = torch.zeros(L * NKV * 32 * 4 * 66, **f32)  # split-attention partials
        self.zbuf = torch.zeros(8 * L * H + 1024 * 32 + (DIE_PAGES + 1) * 1024, **f32)  # dC (up to 4 copies) + counters, zeroed per launch
        self.dC = self.zbuf[: 8 * L * H]
        self.cnt = self.zbuf[8 * L * H:]
        self.dB = torch.zeros(2 * L * NKV * H, **f32)       # B_ATOMIC uses the first 2*L*H
        self.lm_val = torch.zeros(self.nsm, **f32)
        self.lm_idx = torch.zeros(self.nsm, dtype=torch.int32, device=self.dev)
        self.tokens = torch.zeros(max_ntok + 1, dtype=torch.int32, device=self.dev)
        self.stat = None
        self.tim = None
        self.llb = torch.zeros(3072, dtype=torch.int64, device=self.dev)

    def _die_probe(self):
        """B200 = 2 dies; each 4KB page is homed in one die's L2. Find each SM's die and pick 24 counter pages per die."""
        base = self.zbuf.data_ptr() + (8 * L * H + 1024 * 32) * 4
        off = (-base) % 4096
        pool = base + off
        nsm, npg = self.nsm, DIE_PAGES
        lat = torch.zeros(nsm, npg, **dict(dtype=torch.float32, device=self.dev))
        smid = torch.zeros(nsm, dtype=torch.int32, device=self.dev)
        err = self.lib.mk_die_probe(ctypes.c_void_p(pool), npg, nsm, ctypes.c_void_p(lat.data_ptr()),
                                    ctypes.c_void_p(smid.data_ptr()), ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
        assert err == 0, err
        torch.cuda.synchronize()
        lat, smid = lat.cpu().numpy(), smid.cpu().numpy()
        thr = 0.5 * (lat[:, 0].min() + lat[:, 0].max())
        die_b = (lat[:, 0] > thr).astype(np.int32)  # die 0 := near page 0
        home = np.where(lat[die_b == 0].mean(0) < lat[die_b == 1].mean(0), 0, 1)
        smdie = np.zeros(1024, dtype=np.int32)
        smdie[smid] = die_b
        cpg = []
        pgs = []
        for d in (0, 1):
            pg = np.nonzero(home == d)[0]
            assert len(pg) >= 24 + 128, (d, len(pg))
            cpg += [pool + int(j) * 4096 for j in pg[:24]]
            pgs.append([pool + int(j) * 4096 for j in pg[24:24 + 128]])
        self.cpg_t = torch.tensor(cpg, dtype=torch.int64, device=self.dev)
        vt = np.zeros(256, dtype=np.int64)
        nxt = [0, 0]
        for b in range(2):
            for pr in range(2):
                for l in range(L):
                    for d in range(2):
                        for h in range(2):
                            vt[((((b * 2 + pr) * 16 + l) * 2 + d) * 2 + h)] = pgs[d][nxt[d]]
                            nxt[d] += 1
        self.vtab_t = torch.from_numpy(vt).to(self.dev)
        self.smdie_t = torch.from_numpy(smdie).to(self.dev)
        self.die_info = (int((die_b == 0).sum()), int((die_b == 1).sum()), float(lat.min()), float(thr), float(lat.max()))

    def load_prefill_cache(self, past_key_values, plen):
        for l in range(L):
            k, v = past_key_values[l]
            self.kcache[l, :, :plen] = k[0, :, :plen][..., PERM64].to(torch.bfloat16)
            self.vcache[l, :, :plen] = v[0, :, :plen].to(torch.bfloat16)

    def params(self, pos0, ntok, logits=None):
        p = Params()
        for n, t in [("streams", self.streams), ("meta", self.meta), ("embed", self.embed), ("attn_norm", self.attn_norm),
                     ("mlp_norm", self.mlp_norm), ("final_norm", self.final_norm), ("rope_cos", self.rope_cos),
                     ("rope_sin", self.rope_sin), ("kcache", self.kcache), ("vcache", self.vcache), ("qbuf", self.qbuf),
                     ("Mp", self.apart),
                     ("dB", self.dB), ("dC", self.dC), ("cnt", self.cnt), ("lm_val", self.lm_val),
                     ("lm_idx", self.lm_idx), ("tokens", self.tokens)]:
            setattr(p, n, t.data_ptr())
        p.logits = logits.data_ptr() if logits is not None else None
        p.tim = self.tim.data_ptr() if self.tim is not None else None
        p.stat = self.stat.data_ptr() if self.stat is not None else None
        p.smap = self.smap_t.data_ptr() if self.smap_t is not None else None
        p.cpg = self.cpg_t.data_ptr() if self.cpg_t is not None else None
        p.smdie = self.smdie_t.data_ptr() if self.smdie_t is not None else None
        p.vtab = self.vtab_t.data_ptr() if self.vtab_t is not None else None
        p.ll = self.llb.data_ptr()
        if self.pool:
            p.pool_w = self.lm[V - self.pool:].data_ptr()
            p.pool_row0, p.pool_units = V - self.pool, self.pool // 2
        p.pos0, p.ntok, p.maxlen, p.nsm = pos0, ntok, self.maxlen, self.nsm
        p.eps, p.attn_scale, p.vocab = self.eps, self.attn_scale, V
        assert pos0 + ntok <= self.maxlen and ntok + 1 <= self.tokens.numel()
        return p

    def launch(self, p, stream=None, lib=None):
        self.zbuf.zero_()
        self.dB.zero_()
        self.llb.zero_()
        st = torch.cuda.current_stream().cuda_stream if stream is None else stream
        err = (lib or self.lib).mk_launch(ctypes.byref(p), ctypes.c_void_p(st))
        if err:
            raise RuntimeError(f"mk_launch error {err}")

    def generate(self, first_token, pos0, ntok, logits=None):
        self.tokens[0] = first_token
        p = self.params(pos0, ntok, logits)
        self.launch(p)
        return self.tokens[: ntok + 1]
