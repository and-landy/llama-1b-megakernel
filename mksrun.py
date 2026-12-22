"""Host side of mks.cu (Q-token verify forward). Packs weights into 8KB fragment-order tiles, one stream per SM."""
import ctypes, os
import numpy as np
import torch

H, L, NH, NKV, HD, I = 2048, 16, 32, 8, 64, 8192
QMAX = 8
PERM64 = torch.stack([torch.arange(32), torch.arange(32) + 32], 1).flatten()


def split(n, parts):
    b = np.round(np.linspace(0, n, parts + 1)).astype(np.int64)
    return [int(x) for x in b]


def tiles_8x512(W):
    """W [R, 2048] -> [R/8, 4, 4096] tiles (row block, col tile), fragment order [j][n][q][half][e]."""
    R = W.shape[0]
    return W.reshape(R // 8, 8, 4, 32, 2, 4, 2).permute(0, 2, 3, 1, 5, 4, 6).reshape(R // 8, 4, 4096)


def tiles_64x64(W):
    """W [R, 64] -> [R/64, 4096] tiles: 8 row blocks x 4 k-steps, each [n][q][half][e]."""
    R = W.shape[0]
    return W.reshape(R // 64, 8, 8, 4, 2, 4, 2).permute(0, 1, 3, 2, 5, 4, 6).reshape(R // 64, 4096)


class Params(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in [
        "streams", "meta", "embed", "attn_norm", "mlp_norm", "final_norm", "rope_cos", "rope_sin", "kcache", "vcache",
        "qbuf", "dB", "dC", "cnt", "amax", "tokens", "logits", "feat"]] + [
        ("pos", ctypes.c_int), ("Q", ctypes.c_int), ("maxlen", ctypes.c_int), ("nsm", ctypes.c_int),
        ("eps", ctypes.c_float), ("attn_scale", ctypes.c_float), ("vocab", ctypes.c_int), ("pad", ctypes.c_int)]


class MKS:
    def __init__(self, model, lib="libmks.so", maxlen=4096, nsm=148, device="cuda"):
        self.lib = ctypes.CDLL(os.path.abspath(lib))
        assert self.lib.mks_sizeof_params() == ctypes.sizeof(Params), (self.lib.mks_sizeof_params(), ctypes.sizeof(Params))
        self.model, self.nsm, self.maxlen, self.dev = model, nsm, maxlen, device
        cfg = model.config
        self.eps, self.V = cfg.rms_norm_eps, cfg.vocab_size
        bf = torch.bfloat16
        m, lay = model.model, model.model.layers
        with torch.no_grad():
            self.embed = m.embed_tokens.weight.to(bf).contiguous()
            self.attn_norm = torch.stack([lay[l].input_layernorm.weight for l in range(L)]).to(bf).contiguous()
            self.mlp_norm = torch.stack([lay[l].post_attention_layernorm.weight for l in range(L)]).to(bf).contiguous()
            self.final_norm = m.norm.weight.to(bf).contiguous()
            inv_freq = m.rotary_emb.inv_freq.float().to(device)
            fr = torch.arange(maxlen, device=device, dtype=torch.float32)[:, None] * inv_freq[None, :]
            self.rope_cos, self.rope_sin = fr.cos().contiguous(), fr.sin().contiguous()
            self._build(model)
        f32 = dict(dtype=torch.float32, device=device)
        self.kcache = torch.zeros(L, NKV, maxlen, HD, dtype=bf, device=device)
        self.vcache = torch.zeros(L, NKV, maxlen, HD, dtype=bf, device=device)
        self.qbuf = torch.zeros(QMAX, H, **f32)
        self.dB = torch.zeros(L, QMAX, H, **f32)
        self.dC = torch.zeros(L, QMAX, H, **f32)
        self.cnt = torch.zeros(4096, dtype=torch.int32, device=device)
        self.amax = torch.zeros(QMAX, dtype=torch.int64, device=device)
        self.tok = torch.zeros(QMAX, dtype=torch.int32, device=device)
        self.feat = torch.zeros(QMAX, H, **f32)
        self.logits = torch.zeros(QMAX, self.V, **f32)
        self.attn_scale = HD ** -0.5

    def _build(self, model):
        nsm, bf, dev = self.nsm, torch.bfloat16, self.dev
        lay = model.model.layers
        ab = split(H * 3 // 2 // 8 * 1, nsm)  # 3072 / 8 = 384 QKV blocks
        ab = split(384, nsm)
        head = [s * NH // nsm for s in range(nsm)]
        ot = [0] * nsm; nt = [0] * nsm
        for h in range(NH):
            sms = [s for s in range(nsm) if head[s] == h]
            b = split(32, len(sms))
            for i, s in enumerate(sms):
                ot[s], nt[s] = b[i], b[i + 1] - b[i]
        cbk = split(I // 8, nsm)
        vbk = split(self.V // 8, nsm)
        assert max(np.diff(cbk)) <= 8 and max(np.diff(vbk)) <= 128 and max(np.diff(ab)) <= 4
        per_sm = [[] for _ in range(nsm)]
        for l in range(L):
            at, ml = lay[l].self_attn, lay[l].mlp
            wq = at.q_proj.weight.view(NH, HD, H)[:, PERM64].reshape(NH * HD, H)
            wk = at.k_proj.weight.view(NKV, HD, H)[:, PERM64].reshape(NKV * HD, H)
            qkv = torch.cat([wq, wk, at.v_proj.weight], 0).to(bf)
            A = tiles_8x512(qkv)                                        # [384, 4, 4096]
            wo = at.o_proj.weight.to(bf)                                # [2048, 2048]
            O = [tiles_64x64(wo[:, 64 * h:64 * (h + 1)].contiguous()) for h in range(NH)]   # each [32, 4096]
            G = tiles_8x512(ml.gate_proj.weight.to(bf)); U = tiles_8x512(ml.up_proj.weight.to(bf))  # [1024, 4, 4096]
            GU = torch.cat([G, U], 1)                                   # [1024, 8, 4096]: gate x4, up x4 per block
            wd = ml.down_proj.weight.to(bf)                             # [2048, 8192]
            for s in range(nsm):
                c0, c1 = cbk[s] * 8, cbk[s + 1] * 8
                dsl = torch.zeros(H, 64, dtype=bf, device=dev); dsl[:, :c1 - c0] = wd[:, c0:c1]
                per_sm[s] += [A[ab[s]:ab[s + 1]].reshape(-1, 4096), O[head[s]][ot[s]:ot[s] + nt[s]],
                              GU[cbk[s]:cbk[s + 1]].reshape(-1, 4096), tiles_64x64(dsl)]
        LM = tiles_8x512(model.lm_head.weight.to(bf))                  # [16032, 4, 4096]
        for s in range(nsm):
            per_sm[s].append(LM[vbk[s]:vbk[s + 1]].reshape(-1, 4096))
        streams = [torch.cat(x, 0) for x in per_sm]
        sizes = [x.shape[0] for x in streams]
        self.streams = torch.cat(streams, 0).contiguous()
        del streams, per_sm
        offs = np.concatenate([[0], np.cumsum(sizes)[:-1]]) * 8192
        meta = np.zeros((nsm, 16), dtype=np.int64)
        for s in range(nsm):
            meta[s, :11] = [offs[s] & 0xffffffff, offs[s] >> 32, ab[s], ab[s + 1] - ab[s], head[s], ot[s], nt[s],
                            cbk[s], cbk[s + 1] - cbk[s], vbk[s], vbk[s + 1] - vbk[s]]
        self.meta = torch.from_numpy(meta.astype(np.uint32).view(np.int32)).to(dev)
        self.stream_bytes = int(self.streams.numel() * 2)

    def load_kv(self, past, plen):
        for l in range(L):
            k, v = past[l]
            self.kcache[l, :, :plen] = k[0, :, :plen][..., PERM64].to(torch.bfloat16)
            self.vcache[l, :, :plen] = v[0, :, :plen].to(torch.bfloat16)

    def params(self, pos, Q, logits):
        p = Params()
        for n, t in [("streams", self.streams), ("meta", self.meta), ("embed", self.embed), ("attn_norm", self.attn_norm),
                     ("mlp_norm", self.mlp_norm), ("final_norm", self.final_norm), ("rope_cos", self.rope_cos),
                     ("rope_sin", self.rope_sin), ("kcache", self.kcache), ("vcache", self.vcache), ("qbuf", self.qbuf),
                     ("dB", self.dB), ("dC", self.dC), ("cnt", self.cnt), ("amax", self.amax), ("tokens", self.tok),
                     ("feat", self.feat)]:
            setattr(p, n, t.data_ptr())
        p.logits = self.logits.data_ptr() if logits else None
        p.pos, p.Q, p.maxlen, p.nsm = pos, Q, self.maxlen, self.nsm
        p.eps, p.attn_scale, p.vocab = self.eps, self.attn_scale, self.V
        return p

    def step(self, tokens, pos, logits=False):
        Q = len(tokens)
        assert 1 <= Q <= QMAX and pos + Q <= self.maxlen
        self.tok[:Q] = torch.tensor(tokens, dtype=torch.int32)
        self.dB.zero_(); self.dC.zero_(); self.cnt.zero_(); self.amax.zero_()
        p = self.params(pos, Q, logits)
        err = self.lib.mks_launch(ctypes.byref(p), ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
        if err:
            raise RuntimeError(f"mks_launch error {err}")
        return p

    def argmax(self, Q):
        k = self.amax[:Q].cpu().numpy().astype(np.uint64)
        return [int(0xffffffff - (int(x) & 0xffffffff)) for x in k]
