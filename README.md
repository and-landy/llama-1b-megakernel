# Llama-3.2-1B megakernel for B200

One CUDA kernel that runs the whole decode loop of Llama-3.2-1B at batch size 1, with speculative decoding inside the kernel.

| One B200, 40 held-out prompts x 256 tokens | tok/s | µs/token |
|---|---|---|
| **This kernel, speculative decoding (K=3)** | **4,575** | **218.5** |
| **This kernel, no speculation** | **2,311** | **432.7** |
| Hazy Megakernels, no speculation | 1,436 | 696.2 |
| vLLM + EAGLE (K=3) | 1,388 | 720.6 |
| SGLang + EAGLE (K=3) | 1,127 | 887.4 |
| vLLM | 958 | 1,043.8 |
| SGLang | 903 | 1,107.6 |

The speculative decoding speed changes with the prompt, because it depends on how many guesses are accepted. 4,575 is the average over the 40 prompts. Two prompts run with `demo.py` gave 3,791 and 5,225 tok/s.

Prefill is not included. The draft models used with vLLM and SGLang follow a different format and accept fewer tokens than ours.

## Files

| File | What it is |
|---|---|
| `mks11.cu` | the final kernel |
| `mks10run.py`, `mksrun.py` | lay out the weights and launch `mks11.cu` |
| `demo.py` | generates text with the final kernel, prints its speed and checks it against Hugging Face |
| `mk2.cu`, `mkrun2.py`, `test_mk.py` | an earlier kernel without speculative decoding, its runner and its test |
| `kbench2.cu` | benchmark: the cost of checking 1, 2, 4 or 8 tokens per pass on the matrix units |
| `dieprobe2.cu` | finds which of the B200's two dies owns each 4 KB page |
| `data/gen_vocab.jsonl` | token ids by frequency, used to pick the draft model's vocabulary |

## Requirements

A B200 (the code assumes its 148 SMs), CUDA 13.1, PyTorch 2.11 and transformers 4.48.3.

## Benchmarks

These need no model or Python:

```
nvcc -O3 -std=c++17 -gencode arch=compute_100a,code=sm_100a -o kbench2 kbench2.cu && ./kbench2
nvcc -O3 -std=c++17 -gencode arch=compute_100a,code=sm_100a -o dieprobe2 dieprobe2.cu && ./dieprobe2
```

## Kernel without speculative decoding

```
F="-DRPC=2 -DTRED -DDEFNORM -DHEAD1 -DSPLITH=512 -DBROWS=8 -DDEFER -DB_ATOMIC -DKVL1 -DINCLOC -DEARLYKV -DBTMA -DDIE2"
A="-O3 -std=c++17 -gencode arch=compute_100a,code=sm_100a -shared -Xcompiler -fPIC"
nvcc $A $F -o libmk_best.so mk2.cu
nvcc $A $F -DSTATS -o libmk_best_stats.so mk2.cu
python test_mk.py --lib libmk_best.so --rebal 2
```

This earlier kernel takes about 518 µs per token at 128 output tokens.

## Final kernel

```
nvcc -O3 -DSKIPFC -DQAV -DATTPV -DCOMB2 -DATTW=16 -DGPRE -DDFLAG -DHOIST -DW16 -DW16I -DLRR -DLRRQ -DNOPF \
     -DQSKIP -DSUBSC -DDLITE -DQPH -DFCE -DW16Q -Xptxas --register-usage-level=0 -std=c++17 \
     -gencode arch=compute_100a,code=sm_100a -shared -Xcompiler -fPIC -o libbest.so mks11.cu
curl -LO https://github.com/and-landy/llama-1b-megakernel/releases/download/v1.0/Llama-3.2-1B-draft-v5a.pt
DMI8=1 DLOC=1 LMII=1 python demo.py Llama-3.2-1B-draft-v5a.pt "Why is the sky blue?"
```

The `.pt` file (327 MB) is the trained draft model, a one-layer EAGLE-3-style head that takes the features after target layers 2, 8 and 15. The runner loads it even when speculation is off.

This is research code for one model on one GPU. Many `#ifdef` flags in the sources are experiments that did not help.

## License

The code is MIT.

The draft model was trained on Llama 3.2 outputs and is covered by the [Llama 3.2 Community License](LLAMA_LICENSE.txt), not MIT. See also [NOTICE.txt](NOTICE.txt).

Built with Llama.
