# second vlm round: Qwen/Qwen3-VL-2B-Instruct (pilot)

ada, rtx 2080 ti, fp16, jobs 118501 118503 118505 118507 (choice) and 118511 118513 118516 118521 (open). 200 silhouettes (20 per class), 2600 stimuli.

## forced choice

46800 rows, 200 silhouettes, 2600 stimuli, nonfinite logits in 0 rows, token count mismatches 0.

visual tokens per view: crop@1024 1024, crop@256 256, crop@64 64, native@1024 1024, native@256 256, native@64 64, thumb@1024 196, thumb@256 49, thumb@64 9, tile2@1024 1024, tile2@256 256, tile2@64 64, tile2g@1024 980, tile2g@256 245, tile2g@64 45, tileov@1024 1024, tileov@256 256, tileov@64 64

### whole accuracy, T = 64 (chance 0.10)

| cond | n | native@64 | tile2@64 | tileov@64 | thumb@64 | tile2g@64 | crop@64 |
|---|---|---|---|---|---|---|---|
| solid | 0 | 0.55 | 0.30 | 0.54 | 0.53 | 0.51 | 0.34 |
| arranged | 4 | 0.29 | 0.14 | 0.26 | 0.26 | 0.24 | 0.11 |
| arranged | 16 | 0.38 | 0.14 | 0.30 | 0.33 | 0.34 | 0.12 |
| arranged | 64 | 0.45 | 0.17 | 0.41 | 0.37 | 0.37 | 0.20 |
| arranged | 256 | 0.52 | 0.20 | 0.43 | 0.46 | 0.47 | 0.25 |
| scrambled | 4 | 0.11 | 0.09 | 0.14 | 0.10 | 0.09 | 0.12 |
| scrambled | 16 | 0.12 | 0.09 | 0.13 | 0.10 | 0.10 | 0.10 |
| scrambled | 64 | 0.11 | 0.12 | 0.10 | 0.10 | 0.12 | 0.10 |
| scrambled | 256 | 0.10 | 0.10 | 0.10 | 0.10 | 0.11 | 0.10 |
| conflict | 4 | 0.17 | 0.14 | 0.19 | 0.20 | 0.18 | 0.12 |
| conflict | 16 | 0.26 | 0.13 | 0.19 | 0.28 | 0.22 | 0.13 |
| conflict | 64 | 0.43 | 0.20 | 0.38 | 0.33 | 0.38 | 0.12 |
| conflict | 256 | 0.52 | 0.24 | 0.45 | 0.46 | 0.47 | 0.25 |

### whole accuracy, T = 256 (chance 0.10)

| cond | n | native@256 | tile2@256 | tileov@256 | thumb@256 | tile2g@256 | crop@256 |
|---|---|---|---|---|---|---|---|
| solid | 0 | 0.53 | 0.32 | 0.53 | 0.55 | 0.55 | 0.36 |
| arranged | 4 | 0.32 | 0.13 | 0.26 | 0.33 | 0.29 | 0.13 |
| arranged | 16 | 0.34 | 0.12 | 0.29 | 0.34 | 0.34 | 0.12 |
| arranged | 64 | 0.46 | 0.20 | 0.41 | 0.43 | 0.41 | 0.18 |
| arranged | 256 | 0.50 | 0.23 | 0.46 | 0.50 | 0.50 | 0.28 |
| scrambled | 4 | 0.09 | 0.10 | 0.12 | 0.12 | 0.12 | 0.10 |
| scrambled | 16 | 0.11 | 0.11 | 0.11 | 0.12 | 0.10 | 0.11 |
| scrambled | 64 | 0.12 | 0.12 | 0.10 | 0.10 | 0.10 | 0.12 |
| scrambled | 256 | 0.10 | 0.10 | 0.11 | 0.10 | 0.08 | 0.10 |
| conflict | 4 | 0.17 | 0.11 | 0.15 | 0.18 | 0.14 | 0.10 |
| conflict | 16 | 0.20 | 0.12 | 0.18 | 0.28 | 0.23 | 0.11 |
| conflict | 64 | 0.42 | 0.16 | 0.35 | 0.40 | 0.35 | 0.17 |
| conflict | 256 | 0.53 | 0.23 | 0.53 | 0.47 | 0.50 | 0.26 |

### whole accuracy, T = 1024 (chance 0.10)

| cond | n | native@1024 | tile2@1024 | tileov@1024 | thumb@1024 | tile2g@1024 | crop@1024 |
|---|---|---|---|---|---|---|---|
| solid | 0 | 0.54 | 0.35 | 0.51 | 0.33 | 0.41 | 0.37 |
| arranged | 4 | 0.24 | 0.12 | 0.27 | 0.26 | 0.25 | 0.12 |
| arranged | 16 | 0.32 | 0.13 | 0.29 | 0.31 | 0.32 | 0.14 |
| arranged | 64 | 0.46 | 0.18 | 0.45 | 0.41 | 0.41 | 0.15 |
| arranged | 256 | 0.54 | 0.28 | 0.48 | 0.51 | 0.51 | 0.26 |
| scrambled | 4 | 0.09 | 0.10 | 0.12 | 0.10 | 0.12 | 0.10 |
| scrambled | 16 | 0.10 | 0.09 | 0.12 | 0.10 | 0.08 | 0.10 |
| scrambled | 64 | 0.12 | 0.11 | 0.11 | 0.10 | 0.09 | 0.10 |
| scrambled | 256 | 0.10 | 0.10 | 0.10 | 0.11 | 0.12 | 0.10 |
| conflict | 4 | 0.12 | 0.10 | 0.11 | 0.14 | 0.12 | 0.10 |
| conflict | 16 | 0.15 | 0.10 | 0.15 | 0.18 | 0.14 | 0.10 |
| conflict | 64 | 0.31 | 0.12 | 0.30 | 0.35 | 0.30 | 0.14 |
| conflict | 256 | 0.51 | 0.24 | 0.54 | 0.55 | 0.54 | 0.22 |

### part-animal report on conflict stimuli

| cond | n | native@64 | tile2@64 | tileov@64 | thumb@64 | tile2g@64 | crop@64 | native@256 | tile2@256 | tileov@256 | thumb@256 | tile2g@256 | crop@256 | native@1024 | tile2@1024 | tileov@1024 | thumb@1024 | tile2g@1024 | crop@1024 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| conflict | 4 | 0.72 | 0.64 | 0.56 | 0.31 | 0.46 | 0.90 | 0.88 | 0.85 | 0.83 | 0.67 | 0.81 | 0.94 | 0.94 | 0.92 | 0.94 | 0.88 | 0.92 | 0.95 |
| conflict | 16 | 0.53 | 0.56 | 0.34 | 0.20 | 0.33 | 0.89 | 0.80 | 0.91 | 0.77 | 0.42 | 0.70 | 0.97 | 0.92 | 0.94 | 0.91 | 0.81 | 0.92 | 0.99 |
| conflict | 64 | 0.23 | 0.24 | 0.17 | 0.11 | 0.15 | 0.61 | 0.41 | 0.65 | 0.38 | 0.20 | 0.43 | 0.85 | 0.65 | 0.88 | 0.62 | 0.45 | 0.62 | 0.95 |
| conflict | 256 | 0.12 | 0.11 | 0.13 | 0.09 | 0.06 | 0.26 | 0.17 | 0.24 | 0.15 | 0.12 | 0.14 | 0.41 | 0.26 | 0.35 | 0.23 | 0.16 | 0.25 | 0.57 |

### H3: view minus base, paired over silhouettes (items), 95% bootstrap

excess = (view - base) on arranged minus (view - base) on the solid silhouette, per silhouette.

| T | view | base | arranged n=16,64 | solid | excess n=16,64 | excess all n |
|---|---|---|---|---|---|---|
| 64 | tile2 | native | -0.25 [-0.32, -0.19] | -0.24 [-0.31, -0.17] | -0.01 [-0.10, +0.07] | -0.00 [-0.08, +0.07] |
| 64 | tileov | native | -0.06 [-0.10, -0.01] | -0.01 [-0.06, +0.04] | -0.05 [-0.11, +0.02] | -0.05 [-0.10, +0.01] |
| 64 | tile2g | native | -0.06 [-0.11, -0.00] | -0.04 [-0.10, +0.02] | -0.02 [-0.09, +0.05] | -0.02 [-0.08, +0.05] |
| 64 | crop | native | -0.25 [-0.31, -0.19] | -0.20 [-0.28, -0.13] | -0.05 [-0.14, +0.04] | -0.04 [-0.12, +0.04] |
| 64 | thumb | native | -0.07 [-0.11, -0.01] | -0.02 [-0.08, +0.04] | -0.04 [-0.11, +0.03] | -0.04 [-0.09, +0.03] |
| 64 | tile2g | thumb | +0.01 [-0.02, +0.04] | -0.01 [-0.05, +0.02] | +0.02 [-0.02, +0.07] | +0.02 [-0.02, +0.06] |
| 64 | tile2 | thumb | -0.19 [-0.25, -0.12] | -0.22 [-0.29, -0.14] | +0.03 [-0.05, +0.12] | +0.03 [-0.04, +0.11] |
| 256 | tile2 | native | -0.23 [-0.31, -0.17] | -0.20 [-0.28, -0.13] | -0.03 [-0.12, +0.05] | -0.03 [-0.10, +0.04] |
| 256 | tileov | native | -0.04 [-0.09, +0.01] | +0.01 [-0.04, +0.06] | -0.05 [-0.12, +0.02] | -0.05 [-0.11, +0.01] |
| 256 | tile2g | native | -0.02 [-0.06, +0.02] | +0.03 [-0.02, +0.07] | -0.04 [-0.10, +0.02] | -0.04 [-0.09, +0.01] |
| 256 | crop | native | -0.24 [-0.30, -0.18] | -0.16 [-0.23, -0.10] | -0.08 [-0.17, +0.00] | -0.06 [-0.14, +0.01] |
| 256 | thumb | native | -0.01 [-0.05, +0.03] | +0.02 [-0.02, +0.06] | -0.03 [-0.09, +0.02] | -0.02 [-0.07, +0.03] |
| 256 | tile2g | thumb | -0.01 [-0.03, +0.02] | +0.01 [-0.03, +0.04] | -0.01 [-0.05, +0.03] | -0.02 [-0.05, +0.01] |
| 256 | tile2 | thumb | -0.23 [-0.29, -0.16] | -0.23 [-0.30, -0.14] | +0.00 [-0.08, +0.07] | -0.01 [-0.08, +0.06] |
| 1024 | tile2 | native | -0.23 [-0.29, -0.17] | -0.18 [-0.26, -0.12] | -0.05 [-0.12, +0.03] | -0.03 [-0.10, +0.05] |
| 1024 | tileov | native | -0.02 [-0.06, +0.03] | -0.03 [-0.08, +0.02] | +0.01 [-0.05, +0.08] | +0.02 [-0.04, +0.07] |
| 1024 | tile2g | native | -0.02 [-0.06, +0.02] | -0.13 [-0.20, -0.07] | +0.11 [+0.04, +0.18] | +0.12 [+0.05, +0.18] |
| 1024 | crop | native | -0.24 [-0.30, -0.18] | -0.17 [-0.23, -0.09] | -0.08 [-0.16, -0.00] | -0.06 [-0.13, +0.01] |
| 1024 | thumb | native | -0.03 [-0.07, +0.01] | -0.20 [-0.27, -0.14] | +0.18 [+0.11, +0.26] | +0.19 [+0.12, +0.26] |
| 1024 | tile2g | thumb | +0.01 [-0.02, +0.03] | +0.07 [+0.02, +0.14] | -0.07 [-0.13, -0.01] | -0.07 [-0.13, -0.01] |
| 1024 | tile2 | thumb | -0.21 [-0.28, -0.14] | +0.02 [-0.06, +0.10] | -0.23 [-0.33, -0.13] | -0.21 [-0.31, -0.13] |

primary test (tile2g - thumb, T = 256, excess n = 16, 64) by silhouette set:

- old silhouettes (50): +0.03 [-0.05, +0.13]
- new silhouettes (150): -0.03 [-0.07, +0.02]

### token budget (native), whole accuracy

| cond | n | native@64 | native@256 | native@1024 |
|---|---|---|---|---|
| solid | 0 | 0.55 | 0.53 | 0.54 |
| arranged | 4 | 0.29 | 0.32 | 0.24 |
| arranged | 16 | 0.38 | 0.34 | 0.32 |
| arranged | 64 | 0.45 | 0.46 | 0.46 |
| arranged | 256 | 0.52 | 0.50 | 0.54 |
| scrambled | 256 | 0.10 | 0.10 | 0.10 |

| view | T high - T low | arranged n=16,64 | solid | excess n=16,64 |
|---|---|---|---|---|
| native | 1024 - 64 | -0.03 [-0.07, +0.02] | -0.01 [-0.06, +0.04] | -0.01 [-0.07, +0.05] |
| native | 1024 - 256 | -0.01 [-0.04, +0.03] | +0.01 [-0.03, +0.05] | -0.02 [-0.07, +0.03] |
| native | 256 - 64 | -0.02 [-0.06, +0.03] | -0.02 [-0.07, +0.03] | +0.00 [-0.06, +0.06] |
| tile2 | 1024 - 64 | -0.01 [-0.05, +0.04] | +0.04 [-0.01, +0.10] | -0.05 [-0.12, +0.01] |
| tile2 | 1024 - 256 | -0.01 [-0.04, +0.02] | +0.03 [-0.03, +0.09] | -0.04 [-0.09, +0.03] |
| tile2 | 256 - 64 | +0.00 [-0.04, +0.04] | +0.01 [-0.04, +0.07] | -0.01 [-0.08, +0.04] |
| tile2g | 1024 - 64 | +0.01 [-0.04, +0.07] | -0.10 [-0.17, -0.04] | +0.12 [+0.04, +0.20] |
| tile2g | 1024 - 256 | -0.01 [-0.05, +0.04] | -0.14 [-0.21, -0.07] | +0.14 [+0.06, +0.21] |
| tile2g | 256 - 64 | +0.02 [-0.02, +0.07] | +0.04 [-0.01, +0.10] | -0.02 [-0.09, +0.06] |
| thumb | 1024 - 64 | +0.01 [-0.04, +0.07] | -0.20 [-0.27, -0.12] | +0.21 [+0.12, +0.30] |
| thumb | 1024 - 256 | -0.02 [-0.06, +0.02] | -0.21 [-0.28, -0.15] | +0.19 [+0.12, +0.27] |
| thumb | 256 - 64 | +0.04 [-0.01, +0.08] | +0.02 [-0.04, +0.07] | +0.02 [-0.06, +0.09] |

conflict stimuli (another animal's cutouts as parts), native, paired over silhouettes:

| T high - T low | n | whole | part animal |
|---|---|---|---|
| 1024 - 64 | 16,64 | -0.11 [-0.16, -0.07] | +0.41 [+0.36, +0.46] |
| 1024 - 64 | 256 | -0.01 [-0.07, +0.04] | +0.14 [+0.10, +0.20] |
| 256 - 64 | 16,64 | -0.04 [-0.08, +0.01] | +0.23 [+0.19, +0.28] |
| 256 - 64 | 256 | +0.01 [-0.04, +0.06] | +0.06 [+0.01, +0.11] |
| 1024 - 256 | 16,64 | -0.08 [-0.11, -0.05] | +0.18 [+0.14, +0.21] |
| 1024 - 256 | 256 | -0.02 [-0.07, +0.04] | +0.09 [+0.03, +0.14] |

### part count and configural checks, T = 256

| view | arranged n=256 - n=4 | arranged - scrambled, n=256 |
|---|---|---|
| native@256 | +0.18 [+0.11, +0.27] | +0.40 [+0.32, +0.47] |
| tile2@256 | +0.10 [+0.03, +0.16] | +0.12 [+0.06, +0.19] |
| tileov@256 | +0.20 [+0.12, +0.29] | +0.35 [+0.27, +0.43] |
| thumb@256 | +0.17 [+0.09, +0.26] | +0.40 [+0.32, +0.49] |
| tile2g@256 | +0.21 [+0.14, +0.28] | +0.42 [+0.34, +0.50] |
| crop@256 | +0.15 [+0.09, +0.21] | +0.18 [+0.12, +0.25] |

### predicted label share (all stimuli, top 3)

- native@64: cat 0.26, sheep 0.16, zebra 0.13
- tile2@64: sheep 0.39, zebra 0.22, cat 0.13
- tileov@64: sheep 0.34, zebra 0.17, cat 0.10
- thumb@64: zebra 0.31, sheep 0.26, cat 0.10
- tile2g@64: sheep 0.32, zebra 0.23, cat 0.09
- crop@64: cat 0.42, sheep 0.12, zebra 0.12
- native@256: cat 0.31, elephant 0.11, horse 0.11
- tile2@256: sheep 0.47, cat 0.13, zebra 0.12
- tileov@256: sheep 0.35, horse 0.10, cat 0.10
- thumb@256: cat 0.24, zebra 0.16, sheep 0.15
- tile2g@256: sheep 0.27, cat 0.16, zebra 0.13
- crop@256: cat 0.42, zebra 0.10, cow 0.08
- native@1024: cat 0.33, elephant 0.13, horse 0.10
- tile2@1024: sheep 0.37, cat 0.20, zebra 0.08
- tileov@1024: sheep 0.25, cat 0.16, elephant 0.11
- thumb@1024: cat 0.32, zebra 0.11, horse 0.10
- tile2g@1024: cat 0.23, sheep 0.16, zebra 0.10
- crop@1024: cat 0.39, cow 0.14, elephant 0.10

### check against the first run (mac, mps, bf16), same 650 stimuli and views at T = 256

| view | stimuli | same answer | whole acc mac | whole acc ada |
|---|---|---|---|---|
| native | 650 | 0.97 | 0.27 | 0.27 |
| tile2 | 650 | 0.96 | 0.12 | 0.12 |
| crop | 650 | 0.98 | 0.13 | 0.13 |

## open-ended

prompt: "What is in this image? Answer in a few words.", greedy, 20 new tokens. 33800 rows, nonfinite scores in 0 rows. scoring: src/arcim/openended.py.

### names the silhouette class

| cond | n | native@64 | tile2@64 | thumb@64 | tile2g@64 | native@256 | tile2@256 | tileov@256 | thumb@256 | tile2g@256 | native@1024 | tile2@1024 | thumb@1024 | tile2g@1024 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| solid | 0 | 0.46 | 0.09 | 0.43 | 0.28 | 0.40 | 0.12 | 0.47 | 0.47 | 0.37 | 0.43 | 0.17 | 0.21 | 0.31 |
| arranged | 4 | 0.04 | 0.01 | 0.13 | 0.10 | 0.03 | 0.01 | 0.04 | 0.04 | 0.04 | 0.01 | 0.00 | 0.02 | 0.03 |
| arranged | 16 | 0.11 | 0.01 | 0.20 | 0.12 | 0.04 | 0.00 | 0.07 | 0.12 | 0.07 | 0.03 | 0.00 | 0.02 | 0.02 |
| arranged | 64 | 0.27 | 0.03 | 0.27 | 0.15 | 0.23 | 0.01 | 0.21 | 0.27 | 0.14 | 0.13 | 0.01 | 0.17 | 0.14 |
| arranged | 256 | 0.36 | 0.07 | 0.37 | 0.34 | 0.32 | 0.06 | 0.34 | 0.39 | 0.28 | 0.27 | 0.04 | 0.28 | 0.30 |
| scrambled | 4 | 0.00 | 0.00 | 0.00 | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| scrambled | 16 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| scrambled | 64 | 0.00 | 0.01 | 0.01 | 0.00 | 0.00 | 0.00 | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| scrambled | 256 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| conflict | 4 | 0.14 | 0.14 | 0.14 | 0.17 | 0.13 | 0.12 | 0.12 | 0.15 | 0.14 | 0.11 | 0.12 | 0.12 | 0.11 |
| conflict | 16 | 0.19 | 0.12 | 0.16 | 0.14 | 0.15 | 0.12 | 0.17 | 0.20 | 0.18 | 0.12 | 0.12 | 0.15 | 0.13 |
| conflict | 64 | 0.33 | 0.08 | 0.23 | 0.22 | 0.27 | 0.08 | 0.26 | 0.30 | 0.29 | 0.20 | 0.10 | 0.27 | 0.27 |
| conflict | 256 | 0.41 | 0.09 | 0.36 | 0.31 | 0.38 | 0.09 | 0.35 | 0.39 | 0.35 | 0.34 | 0.09 | 0.38 | 0.37 |

### names the parts (food or part animal)

| cond | n | native@64 | tile2@64 | thumb@64 | tile2g@64 | native@256 | tile2@256 | tileov@256 | thumb@256 | tile2g@256 | native@1024 | tile2@1024 | thumb@1024 | tile2g@1024 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| arranged | 4 | 0.85 | 0.88 | 0.21 | 0.66 | 0.96 | 0.99 | 0.95 | 0.79 | 0.95 | 0.97 | 0.98 | 0.96 | 0.98 |
| arranged | 16 | 0.76 | 0.85 | 0.12 | 0.58 | 0.96 | 1.00 | 0.98 | 0.65 | 0.98 | 0.99 | 1.00 | 0.97 | 1.00 |
| arranged | 64 | 0.50 | 0.79 | 0.07 | 0.47 | 0.76 | 0.99 | 0.96 | 0.47 | 0.97 | 0.94 | 0.99 | 0.79 | 0.99 |
| arranged | 256 | 0.18 | 0.47 | 0.01 | 0.23 | 0.48 | 0.88 | 0.79 | 0.12 | 0.78 | 0.73 | 0.98 | 0.47 | 0.94 |
| scrambled | 4 | 0.93 | 0.93 | 0.52 | 0.79 | 0.98 | 0.98 | 0.98 | 0.93 | 0.98 | 0.98 | 0.99 | 0.97 | 0.99 |
| scrambled | 16 | 0.93 | 0.94 | 0.46 | 0.74 | 1.00 | 0.99 | 1.00 | 0.86 | 0.99 | 1.00 | 1.00 | 0.99 | 1.00 |
| scrambled | 64 | 0.78 | 0.85 | 0.23 | 0.71 | 0.97 | 0.99 | 1.00 | 0.76 | 0.98 | 1.00 | 1.00 | 0.97 | 1.00 |
| scrambled | 256 | 0.35 | 0.56 | 0.09 | 0.29 | 0.89 | 0.89 | 0.79 | 0.26 | 0.88 | 0.95 | 0.94 | 0.88 | 0.96 |
| conflict | 4 | 0.68 | 0.60 | 0.20 | 0.41 | 0.89 | 0.86 | 0.81 | 0.61 | 0.83 | 0.96 | 0.93 | 0.88 | 0.93 |
| conflict | 16 | 0.45 | 0.53 | 0.07 | 0.23 | 0.83 | 0.87 | 0.77 | 0.38 | 0.79 | 0.94 | 0.95 | 0.81 | 0.94 |
| conflict | 64 | 0.17 | 0.12 | 0.06 | 0.10 | 0.49 | 0.58 | 0.41 | 0.15 | 0.48 | 0.79 | 0.79 | 0.47 | 0.75 |
| conflict | 256 | 0.07 | 0.01 | 0.05 | 0.04 | 0.12 | 0.10 | 0.09 | 0.07 | 0.09 | 0.19 | 0.18 | 0.11 | 0.21 |

### names another animal

| cond | n | native@64 | tile2@64 | thumb@64 | tile2g@64 | native@256 | tile2@256 | tileov@256 | thumb@256 | tile2g@256 | native@1024 | tile2@1024 | thumb@1024 | tile2g@1024 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| solid | 0 | 0.16 | 0.10 | 0.18 | 0.13 | 0.20 | 0.14 | 0.27 | 0.20 | 0.30 | 0.18 | 0.21 | 0.28 | 0.26 |
| arranged | 4 | 0.04 | 0.00 | 0.12 | 0.07 | 0.01 | 0.00 | 0.01 | 0.04 | 0.03 | 0.01 | 0.01 | 0.01 | 0.03 |
| arranged | 16 | 0.06 | 0.01 | 0.09 | 0.07 | 0.03 | 0.00 | 0.03 | 0.09 | 0.01 | 0.01 | 0.00 | 0.02 | 0.01 |
| arranged | 64 | 0.10 | 0.01 | 0.16 | 0.13 | 0.07 | 0.01 | 0.14 | 0.10 | 0.05 | 0.07 | 0.01 | 0.07 | 0.08 |
| arranged | 256 | 0.12 | 0.06 | 0.14 | 0.14 | 0.10 | 0.04 | 0.17 | 0.09 | 0.10 | 0.08 | 0.03 | 0.10 | 0.14 |
| scrambled | 4 | 0.00 | 0.00 | 0.02 | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 |
| scrambled | 16 | 0.00 | 0.00 | 0.02 | 0.01 | 0.00 | 0.00 | 0.01 | 0.00 | 0.01 | 0.00 | 0.00 | 0.00 | 0.01 |
| scrambled | 64 | 0.00 | 0.00 | 0.01 | 0.00 | 0.00 | 0.00 | 0.03 | 0.00 | 0.01 | 0.00 | 0.00 | 0.00 | 0.01 |
| scrambled | 256 | 0.00 | 0.00 | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| conflict | 4 | 0.10 | 0.18 | 0.20 | 0.21 | 0.04 | 0.12 | 0.09 | 0.16 | 0.12 | 0.03 | 0.09 | 0.06 | 0.07 |
| conflict | 16 | 0.15 | 0.22 | 0.14 | 0.28 | 0.03 | 0.10 | 0.12 | 0.14 | 0.15 | 0.01 | 0.10 | 0.04 | 0.06 |
| conflict | 64 | 0.14 | 0.15 | 0.14 | 0.17 | 0.10 | 0.14 | 0.23 | 0.14 | 0.17 | 0.05 | 0.07 | 0.12 | 0.11 |
| conflict | 256 | 0.12 | 0.04 | 0.13 | 0.11 | 0.12 | 0.04 | 0.14 | 0.13 | 0.13 | 0.14 | 0.12 | 0.13 | 0.17 |

### any animal word

| cond | n | native@64 | tile2@64 | thumb@64 | tile2g@64 | native@256 | tile2@256 | tileov@256 | thumb@256 | tile2g@256 | native@1024 | tile2@1024 | thumb@1024 | tile2g@1024 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| solid | 0 | 0.64 | 0.30 | 0.66 | 0.61 | 0.61 | 0.39 | 0.76 | 0.69 | 0.70 | 0.64 | 0.41 | 0.49 | 0.59 |
| arranged | 4 | 0.08 | 0.03 | 0.29 | 0.20 | 0.04 | 0.01 | 0.06 | 0.10 | 0.07 | 0.03 | 0.01 | 0.03 | 0.06 |
| arranged | 16 | 0.20 | 0.02 | 0.34 | 0.26 | 0.07 | 0.01 | 0.09 | 0.23 | 0.10 | 0.04 | 0.00 | 0.04 | 0.04 |
| arranged | 64 | 0.39 | 0.05 | 0.47 | 0.31 | 0.30 | 0.02 | 0.36 | 0.41 | 0.19 | 0.20 | 0.01 | 0.26 | 0.21 |
| arranged | 256 | 0.53 | 0.14 | 0.54 | 0.52 | 0.45 | 0.09 | 0.53 | 0.54 | 0.40 | 0.39 | 0.07 | 0.42 | 0.44 |
| scrambled | 4 | 0.00 | 0.00 | 0.02 | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 |
| scrambled | 16 | 0.00 | 0.00 | 0.03 | 0.02 | 0.00 | 0.00 | 0.01 | 0.00 | 0.01 | 0.00 | 0.00 | 0.00 | 0.01 |
| scrambled | 64 | 0.00 | 0.01 | 0.01 | 0.00 | 0.00 | 0.00 | 0.03 | 0.00 | 0.01 | 0.00 | 0.00 | 0.00 | 0.01 |
| scrambled | 256 | 0.00 | 0.00 | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| conflict | 4 | 0.86 | 0.81 | 0.55 | 0.75 | 0.98 | 0.95 | 0.92 | 0.85 | 0.95 | 1.00 | 0.97 | 0.97 | 0.98 |
| conflict | 16 | 0.78 | 0.72 | 0.42 | 0.68 | 0.94 | 0.93 | 0.93 | 0.72 | 0.92 | 1.00 | 0.98 | 0.93 | 0.97 |
| conflict | 64 | 0.66 | 0.42 | 0.44 | 0.48 | 0.83 | 0.73 | 0.77 | 0.60 | 0.81 | 0.97 | 0.86 | 0.83 | 0.94 |
| conflict | 256 | 0.58 | 0.17 | 0.54 | 0.47 | 0.67 | 0.26 | 0.57 | 0.58 | 0.54 | 0.70 | 0.43 | 0.65 | 0.69 |

### open-ended whole-word rate: view minus base, 95% bootstrap over silhouettes

| view | base | arranged n=16,64 | solid | excess n=16,64 |
|---|---|---|---|---|
| tile2@64 | native@64 | -0.17 [-0.21, -0.13] | -0.36 [-0.43, -0.30] | +0.20 [+0.13, +0.26] |
| tile2g@64 | native@64 | -0.05 [-0.09, -0.02] | -0.17 [-0.23, -0.12] | +0.12 [+0.06, +0.19] |
| tile2g@64 | thumb@64 | -0.10 [-0.13, -0.06] | -0.15 [-0.20, -0.10] | +0.06 [+0.01, +0.12] |
| thumb@64 | native@64 | +0.04 [+0.01, +0.08] | -0.02 [-0.07, +0.03] | +0.06 [+0.01, +0.13] |
| tile2@256 | native@256 | -0.13 [-0.17, -0.10] | -0.28 [-0.34, -0.21] | +0.14 [+0.08, +0.21] |
| tile2g@256 | native@256 | -0.03 [-0.06, +0.00] | -0.03 [-0.09, +0.03] | +0.00 [-0.06, +0.07] |
| tile2g@256 | thumb@256 | -0.09 [-0.12, -0.06] | -0.10 [-0.15, -0.06] | +0.02 [-0.03, +0.08] |
| thumb@256 | native@256 | +0.06 [+0.03, +0.09] | +0.07 [+0.03, +0.13] | -0.02 [-0.08, +0.04] |
| tile2@1024 | native@1024 | -0.07 [-0.10, -0.05] | -0.27 [-0.33, -0.20] | +0.19 [+0.13, +0.26] |
| tile2g@1024 | native@1024 | +0.00 [-0.02, +0.02] | -0.12 [-0.18, -0.06] | +0.12 [+0.06, +0.19] |
| tile2g@1024 | thumb@1024 | -0.02 [-0.04, +0.00] | +0.10 [+0.04, +0.14] | -0.12 [-0.17, -0.06] |
| thumb@1024 | native@1024 | +0.02 [+0.00, +0.04] | -0.22 [-0.28, -0.16] | +0.24 [+0.17, +0.31] |

part-word rate on arranged, view minus native, n = 16, 64:

- tile2@64: +0.19 [+0.14, +0.24]
- tile2g@64: -0.10 [-0.16, -0.05]
- thumb@64: -0.53 [-0.58, -0.48]
- tile2@256: +0.14 [+0.10, +0.17]
- tile2g@256: +0.12 [+0.09, +0.15]
- thumb@256: -0.30 [-0.35, -0.25]
- tile2@1024: +0.03 [+0.01, +0.04]
- tile2g@1024: +0.03 [+0.01, +0.04]
- thumb@1024: -0.09 [-0.12, -0.06]

### most common answers per view (arranged, n = 64)

- native@64: "fruit" 44; "food" 14; "giraffe" 11; "broccoli" 10; "horse" 10
- tile2@64: "a collection of orange slices and peels" 3; "a collage of various fruits, including apples, oranges, and grapes, arranged in a colorful, abstract" 3; "a collection of autumn leaves" 3; "a collection of colorful, abstract, and fragmented shapes" 3; "a collage of various food items, including bananas, broccoli, and other vegetables" 2
- thumb@64: "horse" 23; "fruit" 12; "giraffe" 12; "elephant" 11; "map" 10
- tile2g@64: "a collection of golden, orange, and yellow fruit slices, possibly oranges or tangerines, arranged" 2; "a close-up of a leafy green vegetable, likely a type of lettuce or spinach, with a" 2; "a collection of autumn leaves" 2; "a collage of various fruits and vegetables, including apples, oranges, grapes, and leafy greens," 2; "a collection of animal-shaped, colorful, and abstract objects" 1
- native@256: "fruit" 38; "broccoli" 20; "oranges" 19; "food" 14; "bananas" 13
- tile2@256: "broccoli" 8; "a pile of oranges and orange slices" 5; "a collection of various fruits, including apples, bananas, and oranges, arranged in a pile" 4; "a collection of various food items, including carrots, nuts, and other ingredients" 3; "a collection of various fruits, including apples, bananas, and oranges" 3
- tileov@256: "broccoli" 6; "a horse made of fruit" 3; "a collage of various fruits, including apples, bananas, and oranges, arranged in the shape of a" 3; "a collage of various food items, including carrots, broccoli, and other vegetables" 2; "a giraffe made of fruit" 2
- thumb@256: "fruit" 40; "food" 17; "giraffe" 13; "horse" 9; "dog" 8
- tile2g@256: "broccoli" 5; "a collage of various food items, including carrots, nuts, and other ingredients" 4; "a collage of food items, including bananas, pineapples, and other fruits, arranged in the" 3; "a collage of various food items, including carrots, potatoes, and other vegetables" 3; "a collage of various citrus fruits, including oranges, lemons, and tangerines, arranged in" 2
- native@1024: "broccoli" 33; "bananas" 25; "oranges" 25; "apples" 25; "vegetables" 21
- tile2@1024: "a pile of oranges and orange slices" 13; "a pile of chopped broccoli and other green vegetables" 9; "a pile of chopped broccoli" 7; "broccoli" 6; "a pile of chopped vegetables, including carrots, beans, and other ingredients" 3
- thumb@1024: "fruit" 40; "broccoli" 19; "oranges" 18; "vegetables" 16; "food" 14
- tile2g@1024: "broccoli" 5; "a pile of oranges and orange slices" 4; "a collage of various fruits, including apples, bananas, and oranges, arranged in a shape resembling a" 3; "a collage of orange slices and whole oranges forming the shape of a horse" 3; "a collage of various food items, including carrots, onions, and other vegetables" 3

