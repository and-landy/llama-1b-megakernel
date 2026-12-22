# Demo: real prompts -> text from the megakernel (K=0 and speculative K=3), speed, and a token-by-token check vs HuggingFace.
# usage: python demo.py draft.pt "prompt 1" "prompt 2" ...   (env NT = tokens to generate, default 256)
import torch, sys, os, time, importlib
from transformers import AutoModelForCausalLM, AutoTokenizer
MKS2 = importlib.import_module(os.environ.get("MOD", "mks10run")).MKS2
MODEL = "unsloth/Llama-3.2-1B-Instruct"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).cuda().eval()
draft, prompts = sys.argv[1], sys.argv[2:]
prompts = prompts or ["Explain why the sky is blue to a 10 year old."]
mk = MKS2(model, draft, lib=os.environ.get("LIB", "libbest.so"))
NT = int(os.environ.get("NT", "256"))
eos = set([tok.eos_token_id] + ([tok.convert_tokens_to_ids("<|eot_id|>")]))

def cut(ids):   # stop at end-of-turn like a chat server would
    for i, t in enumerate(ids):
        if t in eos: return ids[:i]
    return ids

def timed(fn, reps=3):
    fn(); torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps): r = fn()
    torch.cuda.synchronize()
    return r, (time.perf_counter() - t0) / reps

for p in prompts:
    ids = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, return_tensors="pt")
    if not torch.is_tensor(ids): ids = ids["input_ids"]
    ids = ids.cuda()[0]
    P = len(ids)
    pos0, tok0 = mk.prefill(ids)
    res = {}
    for K in (0, 3):
        (out, st), sec = timed(lambda: mk.run(pos0, tok0, NT, K))
        res[K] = (out[:NT].tolist(), sec, (NT / st[0].item()) if K else None)
    # HuggingFace reference (same bf16 weights, greedy, with KV cache)
    hf_out, hf_sec = timed(lambda: model.generate(ids[None], max_new_tokens=NT, do_sample=False,
                                                  temperature=None, top_p=None, pad_token_id=tok.eos_token_id), reps=1)
    hf = hf_out[0, P:].tolist(); hf_n = max(1, len(hf))
    o0, o3 = res[0][0], res[3][0]
    n_eot = len(cut(o3))   # tokens up to end-of-turn (a server would stop there)
    # teacher-forced check: HF logits on our own sequence; every token we emit must be HF's argmax or a bf16 tie
    with torch.no_grad():
        seq = torch.tensor(ids.tolist() + o3, device="cuda")[None]
        lg = model(seq).logits[0, P - 1:P - 1 + NT].float()
    top2 = lg.topk(2, -1)
    ours = torch.tensor(o3, device="cuda")
    mism = (lg.argmax(-1) != ours).nonzero().flatten().tolist()
    margins = [round(float(lg[i, top2.indices[i, 0]] - lg[i, ours[i]]), 4) for i in mism]
    hf = cut(hf)
    first_div = next((i for i, (a, b) in enumerate(zip(cut(o3), hf)) if a != b), None)
    print("=" * 100)
    print("PROMPT:", p)
    print("-" * 100)
    print("MEGAKERNEL OUTPUT (K=3 speculative):\n" + tok.decode(cut(o3)))
    print("-" * 100)
    print(f"speed for {NT} tokens:  megakernel K=0 {res[0][1]*1e6/NT:.1f} us/tok ({NT/res[0][1]:.0f} tok/s)   "
          f"K=3 {res[3][1]*1e6/NT:.1f} us/tok ({NT/res[3][1]:.0f} tok/s, {res[3][2]:.2f} tok/round)   "
          f"HF generate {hf_sec*1e6/hf_n:.0f} us/tok ({hf_n/hf_sec:.0f} tok/s)")
    print(f"K=0 and K=3 outputs identical: {o0 == o3}")
    same = cut(o3) == hf
    print(f"answer length {n_eot} tokens before end-of-turn (kernel always runs {NT}; tokens after end-of-turn are not part of the answer)")
    print(f"identical to HF generate text (up to end-of-turn): {same}" + ("" if same else f" (first difference at token {first_div}; HF generate itself uses a different bf16 evaluation order, see teacher-forced line)"))
    print(f"teacher-forced vs HF: {len(mism)}/{NT} tokens not HF argmax; logit gap at those = {margins} (0 = exact tie)")
    if not same and first_div is not None:
        print("HF text from the first difference on:\n" + tok.decode(cut(hf[first_div:]))[:400])
