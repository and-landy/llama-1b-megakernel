import argparse
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import importlib

ap = argparse.ArgumentParser()
ap.add_argument("--lib", default="libmk.so")
ap.add_argument("--ntok", type=int, default=128)
ap.add_argument("--check", type=int, default=1)
ap.add_argument("--bench", default="128,512")
ap.add_argument("--prompt", default="tell me a funny joke about cookies")
ap.add_argument("--iters", type=int, default=20)
ap.add_argument("--nobalance", action="store_true")
ap.add_argument("--mod", default="mkrun2")
ap.add_argument("--rebal", type=int, default=0)
args = ap.parse_args()
_m = importlib.import_module(args.mod)
MODEL, MegaKernel, V = _m.MODEL, _m.MegaKernel, _m.V

torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).cuda().eval()
t0 = time.time()
mk = MegaKernel(model, lib=args.lib, maxlen=4096, balance=not args.nobalance)
if mk.speed is not None: print(f"probe: per-SM time min {mk.probe_times.min():.1f} max {mk.probe_times.max():.1f} us")
for _i in range(args.rebal):
    b = mk.rebalance()
    print("rebalance %d: before C max/mean %.2f/%.2f us/layer, LM max/mean %.2f/%.2f us" % (_i, *b))
torch.cuda.synchronize()
print(f"prepared streams in {time.time()-t0:.1f}s, stream bytes/token = {mk.stream_bytes_total/1e9:.4f} GB")

msgs = [{"role": "user", "content": args.prompt}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").cuda()
plen = ids.shape[1]
with torch.no_grad():
    out = model(ids, use_cache=True)
first = int(out.logits[0, -1].argmax())
pkv = out.past_key_values
pkv_list = [(pkv.key_cache[l], pkv.value_cache[l]) for l in range(16)] if hasattr(pkv, "key_cache") else list(pkv)
mk.load_prefill_cache(pkv_list, plen)
print("prompt len", plen, "first token", first)

if args.check:
    n = args.ntok
    logits = torch.zeros(n, V, device="cuda")
    toks = mk.generate(first, plen, n, logits=logits).tolist()
    torch.cuda.synchronize()
    with torch.no_grad():
        ref = model.generate(ids, max_new_tokens=n + 1, do_sample=False, temperature=None, top_p=None)[0, plen:].tolist()
    match = 0
    for a, b in zip(toks, ref):
        if a != b:
            break
        match += 1
    print(f"tokens match HF greedy for first {match}/{n+1}")
    print("MK :", repr(tok.decode(toks)))
    print("REF:", repr(tok.decode(ref)))
    # logits of step 0 vs HF bf16 and fp32 at the same position
    with torch.no_grad():
        ids2 = torch.cat([ids, torch.tensor([[first]], device="cuda")], 1)
        lb = model(ids2).logits[0, -1].float()
        m32 = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32).cuda().eval()
        lf = m32(ids2).logits[0, -1].float()
        del m32
    lm = logits[0]
    print(f"step0 logits: max|mk-fp32|={ (lm-lf).abs().max():.4f}  max|hfbf16-fp32|={(lb-lf).abs().max():.4f}  "
          f"max|mk-hfbf16|={(lm-lb).abs().max():.4f}  argmax mk/bf16/fp32 = {int(lm.argmax())}/{int(lb.argmax())}/{int(lf.argmax())}")
    # compare teacher-forced: HF bf16 logits along MK's own token sequence
    with torch.no_grad():
        seq = torch.cat([ids, torch.tensor([toks], device="cuda")], 1)
        lbs = model(seq).logits[0, plen:plen + n].float()
    err = (lbs - logits).abs().amax(-1)
    agree = (lbs.argmax(-1) == logits.argmax(-1)).float().mean().item()
    print(f"teacher-forced vs HF bf16 over {n} steps: max logit err {err.max():.4f}, mean {err.mean():.4f}, argmax agree {agree*100:.2f}%")
    mis = (lbs.argmax(-1) != logits.argmax(-1)).nonzero().flatten().tolist()
    for i in mis[:8]:
        top = lbs[i].topk(2)
        print(f"  mismatch step {i}: HF top2 {top.indices.tolist()} margin {float(top.values[0]-top.values[1]):.4f}; "
              f"MK pick {int(logits[i].argmax())} (HF logit {float(lbs[i, logits[i].argmax()]):.3f} vs {float(top.values[0]):.3f})")

for n in [int(x) for x in args.bench.split(",") if x]:
    p = mk.params(plen, n)
    mk.tokens[0] = first
    for _ in range(3):
        mk.launch(p)
    torch.cuda.synchronize()
    ts = []
    for _ in range(args.iters):
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        a.record()
        mk.launch(p)
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b))
    ts.sort()
    med = ts[len(ts) // 2]
    print(f"ntok={n}: median {med:.3f} ms total, {med/n*1000:.1f} us/token, {n/med*1000:.1f} tok/s  "
          f"(min {ts[0]/n*1000:.1f} us/token)  eff BW {mk.stream_bytes_total/(med/n*1e-3)/1e12:.2f} TB/s")
