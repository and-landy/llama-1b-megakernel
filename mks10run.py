import os
"""Host side of mks2.cu: speculative decoding (EAGLE-1 head) inside one persistent kernel."""
import ctypes, os, json, glob, collections
import numpy as np
import torch
from transformers.models.llama.modeling_llama import LlamaDecoderLayer, apply_rotary_pos_emb
from mksrun import tiles_8x512, tiles_64x64, split, PERM64, H, L, NH, NKV, HD, I

QMAX, KMAX = 8, 7  # overwritten from the library


class Params(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in [
        "streams", "meta", "embed", "attn_norm", "mlp_norm", "final_norm", "fc_bias", "rope_cos", "rope_sin", "kcache",
        "vcache", "subids", "qbuf", "hbuf", "dB", "dC", "cnt", "amax", "out", "stats"]] + [
        ("pos0", ctypes.c_int), ("tok0", ctypes.c_int), ("ntok", ctypes.c_int), ("K", ctypes.c_int),
        ("maxlen", ctypes.c_int), ("nsm", ctypes.c_int), ("vocab", ctypes.c_int), ("nsub", ctypes.c_int),
        ("eps", ctypes.c_float), ("attn_scale", ctypes.c_float), ("max_rounds", ctypes.c_int), ("pad", ctypes.c_int),
        ("tim", ctypes.c_void_p), ("stat", ctypes.c_void_p), ("cpg", ctypes.c_void_p), ("smdie", ctypes.c_void_p),
        ("eproj", ctypes.c_void_p), ("hF", ctypes.c_void_p), ("snap", ctypes.c_void_p),
        ("lmsc", ctypes.c_void_p), ("lmen", ctypes.c_void_p), ("mlo", ctypes.c_void_p), ("lmwn", ctypes.c_void_p),
        ("dloff", ctypes.c_void_p), ("dlmask", ctypes.c_uint), ("dlpad", ctypes.c_int), ("smrow", ctypes.c_void_p),
        ("qflag", ctypes.c_void_p), ("ffs", ctypes.c_void_p), ("dds", ctypes.c_void_p), ("dgs", ctypes.c_void_p), ("dus", ctypes.c_void_p), ("ddb0", ctypes.c_uint), ("ddb1", ctypes.c_uint), ("dpg", ctypes.c_uint), ("dtot", ctypes.c_uint), ("dbgl", ctypes.c_void_p), ("qkb", ctypes.c_void_p), ("dC64", ctypes.c_void_p), ("lks", ctypes.c_void_p), ("hFs", ctypes.c_void_p), ("kvdie", ctypes.c_uint), ("kvb0", ctypes.c_uint), ("kvb1", ctypes.c_uint), ("kvppr", ctypes.c_uint), ("esum", ctypes.c_void_p), ("ath1", ctypes.c_float), ("ath2", ctypes.c_float)]


def top_vocab(n, files="data/gen_*.jsonl"):
    cnt = collections.Counter()
    for fn in sorted(glob.glob(files)):
        for l in open(fn):
            cnt.update(json.loads(l)["r"])
    ids = [t for t, _ in cnt.most_common(n)]
    return sorted(ids)


class MKS2:
    def __init__(self, model, draft_path, lib="libmks4.so", maxlen=4096, nsm=148, nsub=None, device="cuda"):
        nsub = int(os.environ.get("NSUB", "28672")) if nsub is None else nsub
        self.lib = ctypes.CDLL(os.path.abspath(lib))
        global QMAX, KMAX
        QMAX = self.lib.mks2_qmax(); KMAX = QMAX - 1
        self.MAXLMB = self.lib.mks2_maxlmb() if hasattr(self.lib, "mks2_maxlmb") else 128
        assert self.lib.mks2_sizeof_params() <= ctypes.sizeof(Params), (self.lib.mks2_sizeof_params(), ctypes.sizeof(Params))
        self.model, self.nsm, self.maxlen, self.dev = model, nsm, maxlen, device
        cfg = model.config
        self.eps, self.V = cfg.rms_norm_eps, cfg.vocab_size
        bf = torch.bfloat16
        m, lay = model.model, model.model.layers
        sd = torch.load(draft_path, map_location=device)
        self.dlayer = LlamaDecoderLayer(cfg, layer_idx=0).to(device)
        VF1 = bool(os.environ.get("VF1")); self.VF1 = VF1
        if VF1:   # vLLM-format EAGLE-1 head: fc([emb; feat]) without bias, layer without input_layernorm
            lsd = {k[len("layer."):]: v for k, v in sd.items() if k.startswith("layer.")}
            lsd["input_layernorm.weight"] = torch.ones(cfg.hidden_size, device=device)
            self.dlayer.load_state_dict(lsd)
        else:
            self.dlayer.load_state_dict({k[len("layer."):]: v for k, v in sd.items() if k.startswith("layer.")})
        self.dlayer = self.dlayer.to(bf).eval()
        if VF1:
            W = sd["fc.weight"]
            self.fc_w = torch.cat([W[:, W.shape[1] // 2:], W[:, :W.shape[1] // 2]], 1).to(bf).contiguous()   # -> [feat | emb]
            self.ffw = self.fc_w[:, :2048].contiguous()                     # one source (post-norm final hidden)
            self.fc_b = torch.zeros(cfg.hidden_size, dtype=torch.float32, device=device)
        else:
            self.fc_w = sd["fc.weight"].to(bf)
            fuse = sd["fuse.weight"].float()                                   # [H, 3H]
            self.fuse_w = fuse.to(bf)
            self.ffw = (sd["fc.weight"][:, :2048].float() @ fuse).to(bf)       # W_f @ W_fuse  [H, 3H]
            self.fc_b = sd["fc.bias"].float().contiguous()
        sub = top_vocab(nsub)
        while len(sub) % 8: sub.append(0)
        self.subids = torch.tensor(sub, dtype=torch.int32, device=device)
        self.nsub = len(sub)
        with torch.no_grad():
            self.embed = m.embed_tokens.weight.to(bf).contiguous()
            self.attn_norm = torch.stack([lay[l].input_layernorm.weight for l in range(L)] + [self.dlayer.input_layernorm.weight]).to(bf).contiguous()
            self.mlp_norm = torch.stack([lay[l].post_attention_layernorm.weight for l in range(L)] + [self.dlayer.post_attention_layernorm.weight]).to(bf).contiguous()
            self.final_norm = m.norm.weight.to(bf).contiguous()
            inv_freq = m.rotary_emb.inv_freq.float().to(device)
            fr = torch.arange(maxlen, device=device, dtype=torch.float32)[:, None] * inv_freq[None, :]
            self.rope_cos, self.rope_sin = fr.cos().contiguous(), fr.sin().contiguous()
            self.wc = self.wv = self.ws = None
            self._build(model)
        f32 = dict(dtype=torch.float32, device=device)
        self.kcache = torch.zeros(L + 1, NKV, maxlen, HD, dtype=bf, device=device)
        self.vcache = torch.zeros(L + 1, NKV, maxlen, HD, dtype=bf, device=device)
        self.qbuf = torch.zeros(QMAX, H, **f32)
        self.hbuf = torch.zeros(2, KMAX, QMAX, H, **f32)
        self.dB = torch.zeros(2, L + KMAX, QMAX, H, **f32)
        self.dC = torch.zeros(2, L + KMAX, QMAX, H, **f32)
        self.cnt = torch.zeros(256 * 32, dtype=torch.int32, device=device)
        self.amax = torch.zeros(2, QMAX + KMAX, dtype=torch.int64, device=device)
        self.attn_scale = HD ** -0.5
        # embedding half of the draft fc, precomputed for every token: E'[v] = W_fc[:, H:] @ emb[v]
        We = self.fc_w[:, H:].float()
        self.eproj = torch.empty(self.V, H, dtype=bf, device=device)
        for a in range(0, self.V, 16384):
            self.eproj[a:a + 16384] = (self.embed[a:a + 16384].float() @ We.t()).to(bf)
        del We
        self.hF = torch.zeros(QMAX, H, **f32)
        self.snap = torch.zeros(nsm * 2 * QMAX * H, **f32)
        self.cpg_t = self.smdie_t = None
        self.pool = torch.zeros(65 * 1024, dtype=torch.int32, device=device)   # 64 x 4KB counter pages (+align)
        if self.lib.mks2_die2():
            self._die_probe()

    def _layer_tiles(self, wq, wk, wv, wo, wg, wu, wd, s, ab, head, ot, nt, cbk):
        bf = torch.bfloat16
        qkv = torch.cat([wq.view(NH, HD, H)[:, PERM64].reshape(NH * HD, H), wk.view(NKV, HD, H)[:, PERM64].reshape(NKV * HD, H), wv], 0).to(bf)
        return qkv

    @staticmethod
    def _guh(g, u, c0, c1, tf):   # W16H: 8-row blocks [c0, c1): full 16-row units (gate tiles, up tiles) + one mixed unit (8 gate + 8 up rows)
        n = c1 - c0; nf = n // 2; parts = []
        if nf: parts.append(torch.cat([tf(g[c0 * 8:(c0 + 2 * nf) * 8].contiguous()), tf(u[c0 * 8:(c0 + 2 * nf) * 8].contiguous())], 1).reshape(-1, 4096))
        if n & 1:
            r0 = (c0 + 2 * nf) * 8
            parts.append(tf(torch.cat([g[r0:r0 + 8], u[r0:r0 + 8]], 0).contiguous()).reshape(-1, 4096))
        return torch.cat(parts, 0)
    def _build(self, model):
        nsm, bf, dev = self.nsm, torch.bfloat16, self.dev
        lay = model.model.layers
        self.w16q = bool(self.lib.mks2_w16q()) if hasattr(self.lib, "mks2_w16q") else False
        _wd = int(self.lib.mks2_w16d()) if hasattr(self.lib, "mks2_w16d") else 0
        self.w16d = _wd in (1, 3); self.w16dd = _wd in (1, 2)   # O-proj / down-proj tile layouts
        ab = [2 * x for x in split(192, nsm)] if self.w16q else split(384, nsm)
        head = [s * NH // nsm for s in range(nsm)]
        ot = [0] * nsm; nt = [0] * nsm
        for h in range(NH):
            sms = [s for s in range(nsm) if head[s] == h]
            b = split(32, len(sms))
            for i, s in enumerate(sms):
                ot[s], nt[s] = b[i], b[i + 1] - b[i]
        if os.environ.get("ABANTI") and not self.w16q:   # QKV blocks: give the 3-block shares to SMs with the fewest O tiles
            cnt = np.diff(np.array(ab)); n3 = int((cnt == 3).sum()); order = np.argsort(np.array(nt), kind="stable")
            newc = np.full(nsm, 2, dtype=np.int64); newc[order[:n3]] = 3
            assert newc.sum() == 384
            ab = [0] + np.cumsum(newc).astype(int).tolist()
        def wsplit(n, w, cap):
            w = np.ones(nsm) if w is None else np.asarray(w, dtype=np.float64)
            for _ in range(60):
                b = np.round(np.concatenate([[0], np.cumsum(w)]) / w.sum() * n).astype(np.int64)
                b[0], b[-1] = 0, n
                d = np.diff(b)
                if d.max() <= cap and d.min() >= 1: break
                w = np.where(d > cap, w * cap / np.maximum(d, 1), w)
                w = np.where(d < 1, w * 1.5, w)
            return [int(x) for x in b]
        self.w16 = bool(self.lib.mks2_w16()) if hasattr(self.lib, "mks2_w16") else False
        self.cgu = bool(self.lib.mks2_cgu()) if hasattr(self.lib, "mks2_cgu") else False
        self.w16h = bool(self.lib.mks2_w16h()) if hasattr(self.lib, "mks2_w16h") else False
        cbk = [2 * x for x in wsplit(I // 16, self.wc, 4)] if (self.w16 and not self.w16h) else wsplit(I // 8, self.wc, 8)
        self.w16i = bool(self.lib.mks2_w16i()) if hasattr(self.lib, "mks2_w16i") else False
        vbk = [2 * x for x in wsplit(self.V // 16, self.wv, self.MAXLMB // 2)] if self.w16i else wsplit(self.V // 8, self.wv, self.MAXLMB)
        fbk = split(H // 8, nsm)
        sbk = [2 * x for x in wsplit(self.nsub // 16, self.ws, self.MAXLMB // 2)] if self.w16i else wsplit(self.nsub // 8, self.ws, self.MAXLMB)
        assert max(np.diff(cbk)) <= 8 and max(np.diff(vbk)) <= self.MAXLMB and max(np.diff(ab)) <= 4 and max(np.diff(sbk)) <= self.MAXLMB

        def cgu_pack(X):   # bf16 [n, 4096] -> bf16 view [nGc, 4096] of n x 6672-byte records (lossless)
            n = X.shape[0]
            u = X.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
            e = (u >> 7) & 0xFF
            base = torch.maximum(e.min(1, keepdim=True).values, e.max(1, keepdim=True).values - 31)
            off = e - base
            bad = (off < 0) | (off > 31)
            cnt = bad.sum(1)
            if int(cnt.max()) > 3:
                ci = int(cnt.argmax()); z = int((u[ci] & 0x7FFF == 0).sum()); nz = e[ci][e[ci] > 0]
                print("CGU bad chunk", ci, "of", n, "cnt", int(cnt[ci]), "zeros", z, "nonzero exp range", int(nz.min()) if nz.numel() else -1, int(nz.max()) if nz.numel() else -1, flush=True)
            assert int(cnt.max()) <= 3, int(cnt.max())
            offc = off.clamp(min=0, max=31)
            smb = ((((u >> 15) & 1) << 7) | (u & 0x7F)).to(torch.uint8)
            shn = torch.tensor([0, 16, 4, 20, 8, 24, 12, 28], device=X.device, dtype=torch.int64)
            shh = torch.tensor([0, 4, 1, 5, 2, 6, 3, 7], device=X.device, dtype=torch.int64)
            nw = ((offc & 15).view(n, 512, 8).to(torch.int64) << shn).sum(-1)
            nw = torch.where(nw >= 2 ** 31, nw - 2 ** 32, nw).to(torch.int32).contiguous().view(torch.uint8).view(n, 2048)
            hb = ((offc >> 4).view(n, 512, 8).to(torch.int64) << shh).sum(-1).to(torch.uint8)
            hdr = torch.zeros(n, 16, dtype=torch.uint8, device=X.device)
            hdr[:, 0] = base[:, 0].to(torch.uint8); hdr[:, 1] = cnt.to(torch.uint8)
            for ci in torch.nonzero(cnt).flatten().tolist():
                for x_, pos in enumerate(torch.nonzero(bad[ci]).flatten().tolist()):
                    v = int(u[ci, pos])
                    hdr[ci, 4 + 4 * x_:8 + 4 * x_] = torch.tensor([pos & 255, pos >> 8, v & 255, v >> 8], dtype=torch.uint8)
            RB = int(os.environ.get("CGUB", "6784"))
            rec = torch.cat([hdr, smb, nw, hb, torch.zeros(n, RB - 6672, dtype=torch.uint8, device=X.device)], 1).flatten()
            nGc = (n * RB + 8191) // 8192
            buf = torch.zeros(nGc * 8192, dtype=torch.uint8, device=X.device); buf[:rec.numel()] = rec
            return buf.view(torch.bfloat16).view(nGc, 4096)

        def layer_parts(at_q, at_k, at_v, at_o, g, u, d):
            wq = at_q.view(NH, HD, H)[:, PERM64].reshape(NH * HD, H)
            wk = at_k.view(NKV, HD, H)[:, PERM64].reshape(NKV * HD, H)
            t16 = lambda W: W.reshape(W.shape[0] // 16, 2, 8, 8, 16, 2, 4, 2).permute(0, 3, 4, 2, 6, 5, 1, 7).reshape(W.shape[0] // 16, 8, 4096)
            A = t16(torch.cat([wq, wk, at_v], 0).to(bf)) if self.w16q else tiles_8x512(torch.cat([wq, wk, at_v], 0).to(bf))
            t64w = lambda W: W.reshape(W.shape[0] // 64, 4, 2, 8, 4, 2, 4, 2).permute(0, 1, 4, 3, 6, 5, 2, 7).reshape(W.shape[0] // 64, 4096)
            t64 = t64w if self.w16d else tiles_64x64
            t64d = t64w if self.w16dd else tiles_64x64
            O = [t64(at_o.to(bf)[:, 64 * h:64 * (h + 1)].contiguous()) for h in range(NH)]
            if self.w16:   # [I/16, 16 chunks (8 gate k-tiles, 8 up k-tiles), 4096]: 16 rows x 256 cols, mma A-fragment order
                t16 = lambda W: W.reshape(W.shape[0] // 16, 2, 8, 8, 16, 2, 4, 2).permute(0, 3, 4, 2, 6, 5, 1, 7).reshape(W.shape[0] // 16, 8, 4096)
                GU = torch.cat([t16(g.to(bf)), t16(u.to(bf))], 1)
            else:
                GU = torch.cat([tiles_8x512(g.to(bf)), tiles_8x512(u.to(bf))], 1)
            wd = d.to(bf)
            out = []
            for s in range(nsm):
                c0, c1 = cbk[s] * 8, cbk[s + 1] * 8
                dsl = torch.zeros(H, 64, dtype=bf, device=dev); dsl[:, :c1 - c0] = wd[:, c0:c1]
                out.append([(A[ab[s] // 2:ab[s + 1] // 2] if self.w16q else A[ab[s]:ab[s + 1]]).reshape(-1, 4096), O[head[s]][ot[s]:ot[s] + nt[s]],
                            (self._guh(g, u, cbk[s], cbk[s + 1], t16).reshape(-1, 4096) if self.w16h else (lambda G_: cgu_pack(G_) if self.cgu else G_)((GU[cbk[s] // 2:cbk[s + 1] // 2] if self.w16 else GU[cbk[s]:cbk[s + 1]]).reshape(-1, 4096))), t64d(dsl)])
            return out

        ver = [[] for _ in range(nsm)]
        for l in range(L):
            at, ml = lay[l].self_attn, lay[l].mlp
            parts = layer_parts(at.q_proj.weight, at.k_proj.weight, at.v_proj.weight, at.o_proj.weight,
                                ml.gate_proj.weight, ml.up_proj.weight, ml.down_proj.weight)
            for s in range(nsm): ver[s] += parts[s]
        # LM8: int8 per-row LM head (verify: certified bound + exact recompute; draft sub-LM: approximate)
        Wl = model.lm_head.weight.float()
        if os.environ.get("LME4"):
            lsc = (Wl.abs().amax(1) / 448.0).clamp(min=1e-12)
            qe = (Wl / lsc[:, None]).to(torch.float8_e4m3fn)
            dn = (Wl - qe.float() * lsc[:, None]).norm(dim=1)
        else:
            lsc = (Wl.abs().amax(1) / 127.0).clamp(min=1e-12)
            ql = torch.round(Wl / lsc[:, None]).clamp(-127, 127)
            dn = (Wl - ql * lsc[:, None]).norm(dim=1)
        self.lmsc = lsc.contiguous()
        LMII = bool(os.environ.get("LMII"))
        self.lmen = (dn if LMII else dn + 8e-4 * Wl.norm(dim=1)).contiguous()
        self.lmwn = Wl.norm(dim=1).contiguous()
        self.mlo = torch.zeros(2 * QMAX, dtype=torch.int32, device=dev)
        self.qflag = torch.zeros(384, dtype=torch.int32, device=dev)
        ql8 = qe.view(torch.uint8) if os.environ.get("LME4") else ql.to(torch.int8).view(torch.uint8)
        del Wl
        def t8(u8):   # uint8 [R, 2048] -> bf16 view [R/8, 2, 4096]: per tile [kg 16][n 8][q 4][ks 4][half 2][e 2]
            R = u8.shape[0]
            if self.w16i:   # W16I: [R/16, 4 chunks of 512 cols, 8 KB]: m16n8k32 A fragments [ks 16][g 8][q 4][kh 2][rh 2][e 4]
                return u8.reshape(R // 16, 2, 8, 4, 16, 2, 4, 4).permute(0, 3, 4, 2, 6, 5, 1, 7).reshape(R // 16, 4, 8192).contiguous().view(torch.bfloat16)
            if LMII:   # m16n8k32 B fragments: [kp 16][n 8][q 4][h 2][bsel 2][e 4]
                return u8.reshape(R // 8, 8, 2, 16, 2, 2, 4, 4).permute(0, 2, 3, 1, 6, 4, 5, 7).reshape(R // 8, 2, 8192).contiguous().view(torch.bfloat16)
            return u8.reshape(R // 8, 8, 2, 16, 4, 2, 4, 2).permute(0, 2, 3, 1, 6, 4, 5, 7).reshape(R // 8, 2, 8192).contiguous().view(torch.bfloat16)
        LM = t8(ql8)
        F1 = tiles_8x512(self.fc_w[:, :H].contiguous())
        NFS = 1 if self.VF1 else 3
        FF = [tiles_8x512(self.ffw[:, k * H:(k + 1) * H].contiguous()) for k in range(NFS)]
        self.ffs = None
        if os.environ.get("FFI8"):   # fc feature weights as int8 rows (t8 = LMII layout, defined below)
            def q8r_(w):
                w = w.float(); sc = (w.abs().amax(1) / 127.0).clamp(min=1e-12)
                return torch.round(w / sc[:, None]).clamp(-127, 127).to(torch.int8).view(torch.uint8).contiguous(), sc
            def t8_(u8):
                R = u8.shape[0]
                return u8.reshape(R // 8, 8, 2, 16, 2, 2, 4, 4).permute(0, 2, 3, 1, 6, 4, 5, 7).reshape(R // 8, 2, 8192).contiguous().view(torch.bfloat16)
            qs = [q8r_(self.ffw[:, k * H:(k + 1) * H]) for k in range(3)] + [q8r_(self.fc_w[:, :H])]
            FF = [t8_(q) for q, _ in qs[:3]]; F1 = t8_(qs[3][0])
            self.ffs = torch.stack([sc for _, sc in qs]).contiguous()
        for s in range(nsm):
            for k in range(NFS):
                ver[s].append(FF[k][fbk[s]:fbk[s + 1]].reshape(-1, 4096))
            ver[s].append((LM[vbk[s] // 2:vbk[s + 1] // 2] if self.w16i else LM[vbk[s]:vbk[s + 1]]).reshape(-1, 4096))
        # draft pass: fc (feature half for my blocks, then embedding half), layer, sub-vocab LM
        dl = self.dlayer
        dparts = layer_parts(dl.self_attn.q_proj.weight, dl.self_attn.k_proj.weight, dl.self_attn.v_proj.weight,
                             dl.self_attn.o_proj.weight, dl.mlp.gate_proj.weight, dl.mlp.up_proj.weight, dl.mlp.down_proj.weight)
        _sq = ql8[self.subids.long()].contiguous()
        if os.environ.get("SUBQ4"):   # emulate int4 sub-LM rows (step 16 in int8 units, same row scale)
            _st = int(os.environ["SUBQ4"])
            _sq = (torch.round(_sq.view(torch.int8).float() / _st).clamp(-(127 // _st), 127 // _st) * _st).to(torch.int8).view(torch.uint8).contiguous()
        SUB = t8(_sq)
        self.dgs = self.dus = None
        if os.environ.get("DMI8"):   # draft gate/up int8 rows (same tile layout as the LMII LM)
            def q8r(w):
                w = w.float(); sc = (w.abs().amax(1) / 127.0).clamp(min=1e-12)
                return torch.round(w / sc[:, None]).clamp(-127, 127).to(torch.int8).view(torch.uint8), sc.contiguous()
            qg, self.dgs = q8r(dl.mlp.gate_proj.weight); qu, self.dus = q8r(dl.mlp.up_proj.weight)
            if hasattr(self.lib, "mks2_vi8") and self.lib.mks2_vi8():   # verifier gate/up int8 too (layers 0..15, draft last)
                gs_, us_ = [], []
                for l_ in range(L):
                    qg_, sg_ = q8r(lay[l_].mlp.gate_proj.weight); qu_, su_ = q8r(lay[l_].mlp.up_proj.weight)
                    G8_ = torch.cat([t8(qg_.contiguous()), t8(qu_.contiguous())], 1)
                    for s_ in range(nsm): ver[s_][4 * l_ + 2] = (G8_[cbk[s_] // 2:cbk[s_ + 1] // 2] if self.w16i else G8_[cbk[s_]:cbk[s_ + 1]]).reshape(-1, 4096)
                    gs_.append(sg_); us_.append(su_)
                self.dgs = torch.cat(gs_ + [self.dgs]).contiguous(); self.dus = torch.cat(us_ + [self.dus]).contiguous()
                if hasattr(self.lib, "mks2_vq8") and self.lib.mks2_vq8():   # QKV int8: layers 0..15, draft last
                    qs_all = []
                    def qkv8(at_):
                        wq_ = at_.q_proj.weight.view(NH, HD, H)[:, PERM64].reshape(NH * HD, H)
                        wk_ = at_.k_proj.weight.view(NKV, HD, H)[:, PERM64].reshape(NKV * HD, H)
                        return q8r(torch.cat([wq_, wk_, at_.v_proj.weight], 0))
                    def qslice(qW_, s_):
                        r0, r1 = ab[s_] * 8, ab[s_ + 1] * 8
                        n16 = ((r1 - r0) + 15) // 16 * 16
                        sl_ = torch.zeros(n16, H, dtype=torch.uint8, device=dev); sl_[:r1 - r0] = qW_[r0:r1]
                        return t8(sl_.contiguous()).reshape(-1, 4096)
                    for l_ in range(L):
                        qW_, sW_ = qkv8(lay[l_].self_attn)
                        for s_ in range(nsm): ver[s_][4 * l_ + 0] = qslice(qW_, s_)
                        qs_all.append(sW_)
                    qW_, sW_ = qkv8(dl.self_attn)
                    for s_ in range(nsm): dparts[s_][0] = qslice(qW_, s_)
                    qs_all.append(sW_)
                    self.dds = torch.cat(qs_all).contiguous()
                if hasattr(self.lib, "mks2_vd8") and self.lib.mks2_vd8():   # all down-projs int8: layers 0..15, draft last
                    ds_ = []
                    def d8tiles(w_, s_):
                        qd_, sd_ = q8r(w_)
                        c0, c1 = cbk[s_] * 8, cbk[s_ + 1] * 8
                        dsl_ = torch.zeros(H, 64, dtype=torch.uint8, device=dev); dsl_[:, :c1 - c0] = qd_[:, c0:c1]
                        return dsl_.reshape(16, 16, 8, 2, 2, 4, 4).permute(0, 1, 3, 2, 5, 4, 6).reshape(16, 8192).contiguous().view(torch.bfloat16), sd_
                    for l_ in range(L):
                        for s_ in range(nsm): ver[s_][4 * l_ + 3], sd_ = d8tiles(lay[l_].mlp.down_proj.weight, s_)
                        ds_.append(sd_)
                    for s_ in range(nsm): dparts[s_][3], sd_ = d8tiles(dl.mlp.down_proj.weight, s_)
                    ds_.append(sd_)
                    self.dds = torch.cat(ds_).contiguous()
            GU8 = torch.cat([t8(qg.contiguous()), t8(qu.contiguous())], 1)     # [I/8, 4, 4096]
            for s_ in range(nsm): dparts[s_][2] = (self._guh(qg, qu, cbk[s_], cbk[s_ + 1], t8) if self.w16h else GU8[cbk[s_] // 2:cbk[s_ + 1] // 2] if self.w16i else GU8[cbk[s_]:cbk[s_ + 1]]).reshape(-1, 4096)
            if os.environ.get("DMD8"):   # draft down: int8 rows, per SM 64-col slice in 16 chunks of 128 rows
                qd, self.dds = q8r(dl.mlp.down_proj.weight)          # [2048, 8192] uint8, scales [2048]
                for s_ in range(nsm):
                    c0, c1 = cbk[s_] * 8, cbk[s_ + 1] * 8
                    dsl = torch.zeros(H, 64, dtype=torch.uint8, device=dev); dsl[:, :c1 - c0] = qd[:, c0:c1]
                    t_ = dsl.reshape(16, 16, 8, 2, 2, 4, 4).permute(0, 1, 3, 2, 5, 4, 6).reshape(16, 8192).contiguous()
                    dparts[s_][3] = t_.view(torch.bfloat16)
        streams, sizes, ctv, ctd = [], [], [], []
        for s in range(nsm):
            v = torch.cat(ver[s], 0)
            d = torch.cat(dparts[s] + [F1[fbk[s]:fbk[s + 1]].reshape(-1, 4096), (SUB[sbk[s] // 2:sbk[s + 1] // 2] if self.w16i else SUB[sbk[s]:sbk[s + 1]]).reshape(-1, 4096)], 0)
            _pc = int(os.environ.get("PADC", "0"))   # layout experiment: zero chunks appended to each SM's stream
            _pad = [torch.zeros(_pc * 4096 if v.dtype != torch.uint8 else _pc * 8192, dtype=v.dtype, device=v.device).view(-1, v.shape[1])] if _pc else []
            streams.append(torch.cat([v, d] + _pad, 0)); sizes.append(v.shape[0] + d.shape[0] + (_pad[0].shape[0] if _pc else 0)); ctv.append(v.shape[0]); ctd.append(d.shape[0])
        if os.environ.get("ILV"):   # interleave: chunk o of SM s at row o * nsm + s (pad to the longest stream)
            _Lm = max(sizes); st = torch.zeros(_Lm, nsm, streams[0].shape[1], dtype=streams[0].dtype, device=dev)
            for s_ in range(nsm): st[:sizes[s_], s_] = streams[s_]
            self.streams = st.view(_Lm * nsm, -1); sizes = [1] * nsm
        else:
            self.streams = torch.cat(streams, 0).contiguous()
        del streams, ver
        offs = np.concatenate([[0], np.cumsum(sizes)[:-1]]) * 8192
        self._sizes, self._offs = list(sizes), offs.copy()
        meta = np.zeros((nsm, 32), dtype=np.int64)
        for s in range(nsm):
            meta[s, :17] = [offs[s] & 0xffffffff, offs[s] >> 32, ab[s], ab[s + 1] - ab[s], head[s], ot[s], nt[s],
                            cbk[s], cbk[s + 1] - cbk[s], vbk[s], vbk[s + 1] - vbk[s], fbk[s], fbk[s + 1] - fbk[s],
                            sbk[s], sbk[s + 1] - sbk[s], ctv[s], ctd[s]]
        self.meta = torch.from_numpy(meta.astype(np.uint32).view(np.int32)).to(dev)
        self.stream_bytes = int(self.streams.numel() * 2)
        self.ctv, self.ctd = ctv[0], ctd[0]

    def rebalance(self, pos0, tok0, iters=2, ntok=48, K=2):
        """Measure per-SM time in the bandwidth-bound loops and re-split MLP / LM / sub-LM blocks by speed."""
        for _ in range(iters):
            self.stat = torch.zeros(self.nsm, 4, dtype=torch.int64, device=self.dev)
            self.run(pos0, tok0, ntok, K); torch.cuda.synchronize()
            st = self.stat.cpu().double().numpy(); self.stat = None
            meta = self.meta.cpu().numpy().view(np.uint32).astype(np.int64)
            ncb, nvb, nsb = meta[:, 8], meta[:, 10], meta[:, 14]
            wc = ncb / np.maximum(st[:, 0], 1.0); wv = nvb / np.maximum(st[:, 1], 1.0); ws = nsb / np.maximum(st[:, 2], 1.0)
            skew = (st[:, 0].max() / st[:, 0].mean(), st[:, 1].max() / st[:, 1].mean(), st[:, 2].max() / st[:, 2].mean())
            self.wc, self.wv, self.ws = wc / wc.mean(), wv / wv.mean(), ws / ws.mean()
            del self.streams; torch.cuda.empty_cache()
            with torch.no_grad():
                self._build(self.model)
                if os.environ.get("DLOC"):   # redo die-local placement for the new splits (measured weights kept)
                    self._rebal = True; self._dloc_place()
            print("rebalance skew (mlp, lm, sub):", tuple(round(x, 3) for x in skew), flush=True)

    def _die_probe(self):
        base = self.pool.data_ptr(); pool = base + (-base) % 4096
        npg = 64
        lat = torch.zeros(self.nsm, npg, dtype=torch.float32, device=self.dev)
        smid = torch.zeros(self.nsm, dtype=torch.int32, device=self.dev)
        assert self.lib.mks2_die_probe(ctypes.c_void_p(pool), npg, self.nsm, ctypes.c_void_p(lat.data_ptr()),
                                       ctypes.c_void_p(smid.data_ptr()), ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)) == 0
        torch.cuda.synchronize()
        lat, smid = lat.cpu().numpy(), smid.cpu().numpy()
        thr = 0.5 * (lat[:, 0].min() + lat[:, 0].max())
        die_b = (lat[:, 0] > thr).astype(np.int32)
        home = np.where(lat[die_b == 0].mean(0) < lat[die_b == 1].mean(0), 0, 1)
        smdie = np.zeros(1024, dtype=np.int32); smdie[smid] = die_b
        cpg = []
        for d in (0, 1):
            pg = np.nonzero(home == d)[0]
            assert len(pg) >= 8, (d, len(pg))
            cpg += [pool + int(j) * 4096 for j in pg[:8]]
        self.cpg_t = torch.tensor(cpg, dtype=torch.int64, device=self.dev)
        self.smdie_t = torch.from_numpy(smdie).to(self.dev)
        self.die_info = (int((die_b == 0).sum()), int((die_b == 1).sum()))
        self._smid, self._dieb, self._smdie_np = smid.copy(), die_b.copy(), smdie.copy()
        self.dloff_t = self.smrow_t = None; self.dlmask = 0
        if os.environ.get("DLOC"):
            self._dloc_place()

    @torch.no_grad()
    def _dloc_place(self):
        """Move each meta row's stream onto 4KB pages homed on the die of the SM that will run it (rows chosen by smid)."""
        dev, nsm = self.dev, self.nsm
        sm0 = sorted(int(x) for x in self._smid[self._dieb == 0]); sm1 = sorted(int(x) for x in self._smid[self._dieb == 1])
        assert len(sm0) + len(sm1) == nsm and len(set(sm0 + sm1)) == nsm
        rowdie = np.array([0] * len(sm0) + [1] * len(sm1))
        smrow = np.zeros(1024, dtype=np.int32)
        for i, sid in enumerate(sm0 + sm1): smrow[sid] = i
        if os.environ.get("DIEBAL", "1") != "0" and not getattr(self, "_rebal", False):   # each die streams half the bytes: per-row work weight n/2 / n_die
            w = np.array([nsm / 2 / len(sm0)] * len(sm0) + [nsm / 2 / len(sm1)] * len(sm1))
            self.wv = self.ws = w / w.mean()
            if os.environ.get("DIEBALV"):   # LM / sub-LM split between die-balanced (1) and uniform (0)
                av_ = float(os.environ["DIEBALV"]); wv_ = av_ * (w / w.mean()) + (1 - av_); self.wv = self.ws = wv_ / wv_.mean()
            if os.environ.get("DIEBALS"):   # sub-LM only
                as_ = float(os.environ["DIEBALS"]); ws_ = as_ * (w / w.mean()) + (1 - as_); self.ws = ws_ / ws_.mean()
            self.wc = None if os.environ.get("DIEBAL", "1") == "2" else w / w.mean()   # 2: gate/up split uniform (8-row granularity)
            if os.environ.get("DIEBALA", "0.5") != "1.0" and os.environ.get("DIEBAL", "1") == "1":   # gate/up split between die-balanced (1) and uniform (0); default 0.5 (measured -1.2% K3)
                al_ = float(os.environ.get("DIEBALA", "0.5")); wc_ = al_ * (w / w.mean()) + (1 - al_); self.wc = wc_ / wc_.mean()
            del self.streams; torch.cuda.empty_cache()
            self._build(self.model)
        sizes = np.array(self._sizes, dtype=np.int64)          # chunks (8KB) per row
        base = np.zeros(nsm, dtype=np.int64)
        for d in (0, 1):
            idx = np.nonzero(rowdie == d)[0]
            base[idx] = np.concatenate([[0], np.cumsum(2 * sizes[idx])[:-1]])
        used = [int((2 * sizes[rowdie == d]).sum()) for d in (0, 1)]
        self.dtot = int(self.dB.numel()); self.dpg = (self.dtot + 1023) // 1024
        need = max(used) + 2 * self.dpg                       # + per-die copies of dB and dC
        self.kvloc = bool(self.lib.mks2_kvloc()) if hasattr(self.lib, "mks2_kvloc") else False
        if self.kvloc:   # KV pages after each die's delta copies; every (layer, kv head, K/V) gets kvppr pages on both dies' logical spaces
            self.kvppr = self.maxlen // 32
            nkvl = self.kcache.shape[0]
            self.kvb = [used[d] + 2 * self.dpg for d in (0, 1)]
            need = max(self.kvb) + nkvl * self.kcache.shape[1] * 2 * self.kvppr
            hd_ = [row * 32 // nsm for row in range(nsm)]
            kvd = 0
            for g_ in range(self.kcache.shape[1]):
                rows_ = [i for i in range(nsm) if hd_[i] // 4 == g_]
                if sum(int(rowdie[i]) for i in rows_) * 2 > len(rows_): kvd |= 1 << g_
            self.kvdie = kvd
        R = need // 256 + 1
        assert R <= 48 * 32, R
        MB2 = 2 << 20
        raw = torch.zeros((R + 1) * MB2, dtype=torch.uint8, device=dev)
        a0 = (-raw.data_ptr()) % MB2
        buf = raw[a0:a0 + R * MB2]
        b0 = buf.data_ptr()
        mask = int(os.environ.get("DLMASK", "0x1ef"), 16)    # measured: die = parity(page & 0x13ef) (bit 12 -> region offset)
        NPR = 8
        pl = [(j * 61 + 3) % 512 for j in range(NPR)]
        addrs = [b0 + r * MB2 + p * 4096 for r in range(R) for p in pl]
        at = torch.tensor(addrs, dtype=torch.int64, device=dev)
        nblk = nsm
        lat = torch.zeros(nblk, len(addrs), dtype=torch.float32, device=dev)
        bsm = torch.zeros(nblk, dtype=torch.int32, device=dev)
        assert self.lib.mks2_addr_probe(ctypes.c_void_p(at.data_ptr()), len(addrs), nblk, ctypes.c_void_p(lat.data_ptr()),
                                        ctypes.c_void_p(bsm.data_ptr()), ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)) == 0
        torch.cuda.synchronize()
        lat, bsm = lat.cpu().numpy(), bsm.cpu().numpy()
        bd = self._smdie_np[bsm]
        home = (np.median(lat[bd == 0], 0) > np.median(lat[bd == 1], 0)).astype(np.int64).reshape(R, NPR)
        par = np.array([bin(p & mask).count("1") & 1 for p in pl])
        votes = home ^ par[None, :]
        off = (votes.sum(1) * 2 > NPR).astype(np.int64)
        agree = (votes == off[:, None]).mean()
        print(f"DLOC probe: vote agreement {agree:.4f}; per-page {np.round((votes == off[:, None]).mean(0), 3).tolist()} pages {pl}; lat0 med {np.median(lat[bd == 0], 0)[:8].round(0).tolist()} lat1 {np.median(lat[bd == 1], 0)[:8].round(0).tolist()}", flush=True)
        assert agree > 0.97, agree
        assert mask & 1
        # rows -> pages: n = base + 2o + h ; r = n >> 8 ; pb = (n & 255) << 1 ; P = r*512 + pb + (parity(pb & mask) ^ off[r] ^ d)
        tab = torch.tensor([bin(i).count("1") & 1 for i in range(512)], dtype=torch.int64, device=dev)
        offt = torch.tensor(off, dtype=torch.int64, device=dev)
        self._tab, self._offt, self._mask = tab, offt, mask
        src = self.streams.view(-1, 2048)                         # 4KB halves in row order
        dst = buf.view(torch.bfloat16).view(-1, 2048)
        for s_ in range(nsm):
            n = base[s_] + torch.arange(2 * sizes[s_], device=dev, dtype=torch.int64)
            rr_ = n >> 8; pb = (n & 255) << 1
            P = rr_ * 512 + pb + (tab[pb & mask] ^ offt[rr_] ^ int(rowdie[s_]))
            assert int(P.max()) < R * 512
            h0 = int(self._offs[s_] // 4096)
            dst[P] = src[h0:h0 + 2 * sizes[s_]]
        meta = self.meta.view(nsm, 32).clone()
        meta[:, 0] = torch.tensor(base, dtype=torch.int32, device=dev); meta[:, 1] = 0
        self.meta = meta.contiguous()
        words = np.zeros(64, dtype=np.uint32)
        for r_ in range(R):
            if off[r_]: words[r_ >> 5] |= np.uint32(1 << (r_ & 31))
        self.dloff_t = torch.from_numpy(words.view(np.int32)).to(dev)
        self.smrow_t = torch.from_numpy(smrow).to(dev)
        self.dlmask = mask
        self.ddb = used
        dp = []
        for d in (0, 1):
            n = used[d] + torch.arange(2 * self.dpg, device=dev, dtype=torch.int64)
            rr_ = n >> 8; pb = (n & 255) << 1
            dp.append(rr_ * 512 + pb + (tab[pb & mask] ^ offt[rr_] ^ d))
        self._dpages = torch.cat(dp)
        self._dstv = buf.view(torch.float32).view(-1, 1024)
        self._raw = raw
        self.streams = buf.view(torch.bfloat16)
        print(f"DLOC: regions {R}, mask {hex(mask)}, rows die0 {len(sm0)} die1 {len(sm1)}, off ones {int(off.sum())}", flush=True)

    @torch.no_grad()
    def _kv_idx(self, layer, isv, T):   # KVLOC: bf16 element offsets of rows (g, s < T) of layer's K or V in self.streams
        dev = self.dev; NKVh = self.kcache.shape[1]
        g = torch.arange(NKVh, device=dev, dtype=torch.int64)[:, None]
        s = torch.arange(T, device=dev, dtype=torch.int64)[None, :]
        d = ((self.kvdie >> g) & 1)
        base = torch.where(d == 1, torch.full_like(d, self.kvb[1]), torch.full_like(d, self.kvb[0]))
        n = base + ((layer * NKVh + g) * 2 + isv) * self.kvppr + (s >> 5)
        r_ = n >> 8; pb = (n & 255) << 1
        P = r_ * 512 + pb + (self._tab[pb & self._mask] ^ self._offt[r_] ^ d)
        return P * 2048 + (s & 31) * 64

    def _kv_write(self, layer, isv, vals):   # vals [NKV, T, 64] bf16
        T = vals.shape[1]
        idx = (self._kv_idx(layer, isv, T)[:, :, None] + torch.arange(64, device=self.dev)).reshape(-1)
        self.streams.view(-1)[idx] = vals.reshape(-1)

    def prefill(self, prompt_ids):
        """Target KV for positions 0..P-2 (HF), draft KV for 0..P-2 (PyTorch draft layer). Returns (pos0, tok0)."""
        P = prompt_ids.shape[0]
        model, bf = self.model, torch.bfloat16
        feats = {}
        if self.VF1:
            hks = [model.model.norm.register_forward_hook(lambda m, i, o: feats.__setitem__("f", o))]   # post final-norm
        else:
            hks = [model.model.layers[li].register_forward_hook(lambda m, i, o, li=li: feats.__setitem__(li, o[0] if isinstance(o, tuple) else o)) for li in (2, 8, 15)]
        out = model(prompt_ids[None, :P - 1], use_cache=True)
        for h_ in hks: h_.remove()
        past = out.past_key_values
        for l in range(L):
            k, v = (past.layers[l].keys, past.layers[l].values) if hasattr(past, "layers") else past[l]
            self.kcache[l, :, :P - 1] = k[0, :, :P - 1][..., PERM64].to(bf)
            self.vcache[l, :, :P - 1] = v[0, :, :P - 1].to(bf)
            if getattr(self, "kvloc", False): self._kv_write(l, 0, k[0, :, :P - 1][..., PERM64].to(bf)); self._kv_write(l, 1, v[0, :, :P - 1].to(bf))
        if self.VF1:
            f = feats["f"][0].float()
        else:
            f3 = torch.cat([feats[li][0].float() for li in (2, 8, 15)], -1)   # [P-1, 3H]
            f = (f3.to(bf) @ self.fuse_w.t()).float()                          # fused feature g
        e = self.embed[prompt_ids[1:P]].float()                     # x_{t+1}
        h = torch.cat([f, e], -1).to(bf) @ self.fc_w.t() + self.fc_b.to(bf)
        ln = h.to(bf) if self.VF1 else self.dlayer.input_layernorm(h.to(bf))
        T = P - 1
        k = self.dlayer.self_attn.k_proj(ln).view(1, T, NKV, HD).transpose(1, 2)
        v = self.dlayer.self_attn.v_proj(ln).view(1, T, NKV, HD).transpose(1, 2)
        posids = torch.arange(T, device=self.dev)[None]
        cos, sin = model.model.rotary_emb(k, posids)
        _, k = apply_rotary_pos_emb(k, k, cos, sin)
        self.kcache[L, :, :T] = k[0][..., PERM64].to(bf)
        self.vcache[L, :, :T] = v[0].to(bf)
        if getattr(self, "kvloc", False): self._kv_write(L, 0, k[0][..., PERM64].to(bf)); self._kv_write(L, 1, v[0].to(bf))
        return P - 1, int(prompt_ids[P - 1])

    def generate(self, prompt_ids, ntok, K):
        pos0, tok0 = self.prefill(prompt_ids)
        return self.run(pos0, tok0, ntok, K)

    def run(self, pos0, tok0, ntok, K):
        assert 0 <= K <= KMAX
        if getattr(self, "_dpages", None) is not None: self._dstv[self._dpages] = 0.0
        self.dB.zero_(); self.dC.zero_(); self.cnt.zero_(); self.amax.zero_(); self.pool.zero_()
        out = torch.zeros(ntok + QMAX, dtype=torch.int32, device=self.dev)
        max_rounds = ntok + 4
        stats = torch.zeros(max_rounds + 4, dtype=torch.int32, device=self.dev)
        p = Params()
        for n, t in [("streams", self.streams), ("meta", self.meta), ("embed", self.embed), ("attn_norm", self.attn_norm),
                     ("mlp_norm", self.mlp_norm), ("final_norm", self.final_norm), ("fc_bias", self.fc_b),
                     ("rope_cos", self.rope_cos), ("rope_sin", self.rope_sin), ("kcache", self.kcache), ("vcache", self.vcache),
                     ("subids", self.subids), ("qbuf", self.qbuf), ("hbuf", self.hbuf), ("dB", self.dB), ("dC", self.dC),
                     ("cnt", self.cnt), ("amax", self.amax), ("out", out), ("stats", stats)]:
            setattr(p, n, t.data_ptr())
        p.pos0, p.tok0, p.ntok, p.K = pos0, tok0, ntok, K
        p.maxlen, p.nsm, p.vocab, p.nsub = self.maxlen, self.nsm, self.V, self.nsub
        p.eps, p.attn_scale, p.max_rounds = self.eps, self.attn_scale, max_rounds
        p.tim = self.tim.data_ptr() if getattr(self, 'tim', None) is not None else None
        p.stat = self.stat.data_ptr() if getattr(self, 'stat', None) is not None else None
        p.cpg = self.cpg_t.data_ptr() if self.cpg_t is not None else None
        p.smdie = self.smdie_t.data_ptr() if self.smdie_t is not None else None
        p.eproj, p.hF, p.snap = self.eproj.data_ptr(), self.hF.data_ptr(), self.snap.data_ptr()
        p.lmsc, p.lmen, p.mlo, p.lmwn = self.lmsc.data_ptr(), self.lmen.data_ptr(), self.mlo.data_ptr(), self.lmwn.data_ptr()
        if self.dloff_t is not None:
            p.dloff, p.dlmask, p.smrow = self.dloff_t.data_ptr(), self.dlmask, self.smrow_t.data_ptr()
            p.ddb0, p.ddb1, p.dpg, p.dtot = self.ddb[0], self.ddb[1], self.dpg, self.dtot
        if self.dgs is not None: p.dgs, p.dus = self.dgs.data_ptr(), self.dus.data_ptr()
        if hasattr(self.lib, "mks2_adepth") and self.lib.mks2_adepth():
            if not hasattr(self, "esum_t"): self.esum_t = torch.zeros(2 * KMAX, dtype=torch.float32, device=self.dev)
            self.esum_t.zero_(); p.esum = self.esum_t.data_ptr()
            p.ath1, p.ath2 = float(os.environ.get("ATH1", "0.06")), float(os.environ.get("ATH2", "0.16"))
        if getattr(self, "kvloc", False): p.kvdie, p.kvb0, p.kvb1, p.kvppr = self.kvdie, self.kvb[0], self.kvb[1], self.kvppr
        if self.ffs is not None: p.ffs = self.ffs.data_ptr()
        if getattr(self, "dds", None) is not None: p.dds = self.dds.data_ptr()
        if hasattr(self.lib, "mks2_subsc") and self.lib.mks2_subsc():
            if getattr(self, "_subsc", None) is None: self._subsc = self.lmsc[self.subids.long()].contiguous()
            p.dds = self._subsc.data_ptr()
        self.mlo.zero_(); self.qflag.zero_(); p.qflag = self.qflag.data_ptr()
        if not hasattr(self, "qkb"):   # DFLAG staging buffer: all entries "not written" (0x7FFFFFFF); the kernel restores it
            self.qkb = torch.full((QMAX * 2560,), 0x7FFFFFFF, dtype=torch.int32, device=self.dev)
        self.qkb.fill_(0x7FFFFFFF)   # robust to an aborted previous launch
        p.qkb = self.qkb.data_ptr()
        if not hasattr(self, "dC64"): self.dC64 = torch.zeros(self.dC.shape, dtype=torch.int64, device=self.dev)
        self.dC64.zero_(); p.dC64 = self.dC64.data_ptr()
        if not hasattr(self, "lks"):   # LMSLOT per-SM LM result slots (0 = empty) and flagged draft fc features
            self.lks = torch.zeros(2 * self.nsm * (2 * QMAX + KMAX), dtype=torch.int64, device=self.dev)
            self.hFs = torch.empty(2 * KMAX * QMAX * self.H if hasattr(self, "H") else 2 * KMAX * QMAX * 2048, dtype=torch.int32, device=self.dev)
        self.lks.zero_(); self.hFs.fill_(0x7FFFFFFF); p.lks = self.lks.data_ptr(); p.hFs = self.hFs.data_ptr()
        if os.environ.get("DBGL"):
            self.dbgl = torch.zeros(max_rounds * 4, dtype=torch.float32, device=self.dev); p.dbgl = self.dbgl.data_ptr()
        self._p, self._keep = p, (out, stats)
        err = self.lib.mks2_launch(ctypes.byref(p), ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
        if err:
            raise RuntimeError(f"mks2_launch error {err}")
        return out, stats
