# second vlm round: Qwen/Qwen3-VL-2B-Instruct (pilot)

control for the thumb@1024 solid dip: native view only, solid and arranged, 144/169/196/225/256 tokens (384/416/448/480/512 px). ada job 118716, gnode046, rtx 2080 ti, fp16, 8 min 35 s.

## forced choice

5000 rows, 200 silhouettes, 1000 stimuli, nonfinite logits in 0 rows, token count mismatches 0.

visual tokens per view: native@144 144, native@169 169, native@196 196, native@225 225, native@256 256

### whole accuracy, T = 144 (chance 0.10)

| cond | n | native@144 |
|---|---|---|
| solid | 0 | 0.52 |
| arranged | 4 | 0.32 |
| arranged | 16 | 0.34 |
| arranged | 64 | 0.43 |
| arranged | 256 | 0.52 |

### whole accuracy, T = 169 (chance 0.10)

| cond | n | native@169 |
|---|---|---|
| solid | 0 | 0.52 |
| arranged | 4 | 0.30 |
| arranged | 16 | 0.33 |
| arranged | 64 | 0.43 |
| arranged | 256 | 0.56 |

### whole accuracy, T = 196 (chance 0.10)

| cond | n | native@196 |
|---|---|---|
| solid | 0 | 0.33 |
| arranged | 4 | 0.26 |
| arranged | 16 | 0.31 |
| arranged | 64 | 0.41 |
| arranged | 256 | 0.51 |

### whole accuracy, T = 225 (chance 0.10)

| cond | n | native@225 |
|---|---|---|
| solid | 0 | 0.51 |
| arranged | 4 | 0.29 |
| arranged | 16 | 0.34 |
| arranged | 64 | 0.46 |
| arranged | 256 | 0.52 |

### whole accuracy, T = 256 (chance 0.10)

| cond | n | native@256 |
|---|---|---|
| solid | 0 | 0.53 |
| arranged | 4 | 0.32 |
| arranged | 16 | 0.34 |
| arranged | 64 | 0.46 |
| arranged | 256 | 0.50 |

### H3: view minus base, paired over silhouettes (items), 95% bootstrap

excess = (view - base) on arranged minus (view - base) on the solid silhouette, per silhouette.

| T | view | base | arranged n=16,64 | solid | excess n=16,64 | excess all n |
|---|---|---|---|---|---|---|

### token budget (native), whole accuracy

| cond | n | native@144 | native@169 | native@196 | native@225 | native@256 |
|---|---|---|---|---|---|---|
| solid | 0 | 0.52 | 0.52 | 0.33 | 0.51 | 0.53 |
| arranged | 4 | 0.32 | 0.30 | 0.26 | 0.29 | 0.32 |
| arranged | 16 | 0.34 | 0.33 | 0.31 | 0.34 | 0.34 |
| arranged | 64 | 0.43 | 0.43 | 0.41 | 0.46 | 0.46 |
| arranged | 256 | 0.52 | 0.56 | 0.51 | 0.52 | 0.50 |

| view | T high - T low | arranged n=16,64 | solid | excess n=16,64 |
|---|---|---|---|---|
| native | 256 - 144 | +0.01 [-0.03, +0.04] | +0.01 [-0.02, +0.04] | -0.00 [-0.05, +0.04] |

adjacent budgets, native:

| T high - T low | arranged n=16,64 | solid | excess n=16,64 |
|---|---|---|---|
| 169 - 144 | -0.01 [-0.04, +0.03] | +0.01 [-0.03, +0.04] | -0.01 [-0.06, +0.04] |
| 196 - 169 | -0.02 [-0.05, +0.01] | -0.19 [-0.25, -0.13] | +0.17 [+0.10, +0.24] |
| 225 - 196 | +0.04 [+0.00, +0.07] | +0.18 [+0.12, +0.24] | -0.14 [-0.22, -0.07] |
| 256 - 225 | -0.00 [-0.03, +0.03] | +0.01 [-0.02, +0.05] | -0.02 [-0.06, +0.03] |

### part count and configural checks, T = 256

| view | arranged n=256 - n=4 | arranged - scrambled, n=256 |
|---|---|---|
| native@256 | +0.18 [+0.11, +0.27] | n/a |

### predicted label share (all stimuli, top 3)

- native@144: cat 0.18, elephant 0.17, horse 0.16
- native@169: cat 0.18, horse 0.18, elephant 0.17
- native@196: cat 0.21, elephant 0.16, horse 0.16
- native@225: cat 0.20, elephant 0.18, horse 0.17
- native@256: elephant 0.19, cat 0.18, horse 0.17

