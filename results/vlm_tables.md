pilot, qwen3-vl-2b-instruct, 650 stimuli, 50 silhouettes, visual tokens per view [256]. mps, bf16, 1971 s wall for the whole run (model load included).

views: native = whole 448 render; tile2 = four quarter tiles as four images (no global view); crop = centre half. chance 0.10.

whole accuracy

| cond | n | native | tile2 | crop |
|---|---|---|---|---|
| solid | 0 | 0.52 | 0.34 | 0.34 |
| arranged | 4 | 0.32 | 0.08 | 0.10 |
| arranged | 16 | 0.32 | 0.08 | 0.14 |
| arranged | 64 | 0.46 | 0.22 | 0.14 |
| arranged | 256 | 0.48 | 0.18 | 0.22 |
| scrambled | 4 | 0.08 | 0.08 | 0.10 |
| scrambled | 16 | 0.12 | 0.10 | 0.14 |
| scrambled | 64 | 0.12 | 0.08 | 0.14 |
| scrambled | 256 | 0.10 | 0.12 | 0.10 |
| conflict | 4 | 0.06 | 0.00 | 0.00 |
| conflict | 16 | 0.12 | 0.00 | 0.02 |
| conflict | 64 | 0.28 | 0.08 | 0.06 |
| conflict | 256 | 0.48 | 0.22 | 0.18 |

part-animal report, conflict

| cond | n | native | tile2 | crop |
|---|---|---|---|---|
| conflict | 4 | 0.84 | 0.86 | 0.94 |
| conflict | 16 | 0.72 | 0.92 | 0.96 |
| conflict | 64 | 0.40 | 0.64 | 0.86 |
| conflict | 256 | 0.14 | 0.22 | 0.44 |

H3: view minus native, whole accuracy, paired by stimulus, averaged over n within silhouette, 95% bootstrap over silhouettes (items = silhouettes)

| view | cond | n | items | diff | 95% ci |
|---|---|---|---|---|---|
| tile2 | arranged | 16,64 | 50 | -0.24 | [-0.37, -0.11] |
| tile2 | arranged | 4,16,64,256 | 50 | -0.26 | [-0.37, -0.14] |
| tile2 | solid | 0 | 50 | -0.18 | [-0.32, -0.04] |
| tile2 | scrambled | 4,16,64,256 | 50 | -0.01 | [-0.10, +0.09] |
| crop | arranged | 16,64 | 50 | -0.25 | [-0.37, -0.13] |
| crop | arranged | 4,16,64,256 | 50 | -0.24 | [-0.35, -0.14] |
| crop | solid | 0 | 50 | -0.18 | [-0.32, -0.06] |
| crop | scrambled | 4,16,64,256 | 50 | +0.01 | [-0.01, +0.04] |

excess drop: (view - native) on arranged minus (view - native) on the solid silhouette, per silhouette, 95% bootstrap. negative = the view hurts the made-of-parts version beyond what it does to the plain outline

| view | n | items | excess | 95% ci |
|---|---|---|---|---|
| tile2 | 16,64 | 50 | -0.06 | [-0.22, +0.11] |
| tile2 | 4,16,64,256 | 50 | -0.07 | [-0.23, +0.08] |
| crop | 16,64 | 50 | -0.07 | [-0.23, +0.10] |
| crop | 4,16,64,256 | 50 | -0.07 | [-0.21, +0.09] |

part count and configural checks per view, paired over silhouettes, 95% bootstrap

| view | check | diff | 95% ci |
|---|---|---|---|
| native | arranged n=256 - n=4 | +0.16 | [+0.04, +0.30] |
| native | arranged - scrambled, n=256 | +0.38 | [+0.20, +0.54] |
| tile2 | arranged n=256 - n=4 | +0.10 | [+0.00, +0.22] |
| tile2 | arranged - scrambled, n=256 | +0.06 | [-0.08, +0.20] |
| crop | arranged n=256 - n=4 | +0.12 | [+0.04, +0.22] |
| crop | arranged - scrambled, n=256 | +0.12 | [+0.00, +0.24] |

predicted label share per view (all stimuli)

- native: cat 0.31, elephant 0.12, zebra 0.10, horse 0.09
- tile2: sheep 0.47, zebra 0.12, cat 0.12, giraffe 0.07
- crop: cat 0.42, zebra 0.12, sheep 0.09, cow 0.08
