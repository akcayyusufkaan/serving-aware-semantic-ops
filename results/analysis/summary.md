# Results summary

On-demand VM prices (USD/h): g2-standard-16 1.147, g4-standard-48 4.500; list prices per 1M tokens: llama 0.18, qwen 0.30

## Control experiment (results/cuad-25*, runs.jsonl)

| Setup | Plan | Strategy | n | Time (s) | GPU (USD) | API (USD) | GPU/API | F1 | Switches | Cache hits |
|---|---|---|---|---|---|---|---|---|---|---|
| L4, one model awake | all_llama | batched | 3 | 549 ± 7 | 0.175 | 0.093 | 1.89 | 0.647 | 0 | 55% |
| L4, one model awake | all_llama | naive | 1 | 4374 | 1.394 | 0.093 | 15.03 | 0.653 | 0 | 55% |
| L4, one model awake | all_qwen | batched | 3 | 349 ± 3 | 0.111 | 0.155 | 0.72 | 0.665 | 0 | 54% |
| L4, one model awake | all_qwen | naive | 1 | 4055 | 1.292 | 0.155 | 8.36 | 0.663 | 0 | 54% |
| L4, one model awake | mixed | batched | 3 | 445 ± 2 | 0.142 | 0.123 | 1.15 | 0.654 | 1 | 54% |
| L4, one model awake | mixed | naive | 1 | 5130 | 1.635 | 0.123 | 13.29 | 0.654 | 319 | 0% |
| L4, one model awake | moa | batched | 3 | 1261 ± 7 | 0.402 | 0.248 | 1.62 | 0.546 | 3 | 47% |
| L4, one model awake | moa | naive | 1 | 11526 | 3.673 | 0.247 | 14.84 | 0.555 | 639 | 0% |
| L4, one model awake, re-run | all_llama | batched | 1 | 545 | 0.174 | 0.093 | 1.87 | 0.653 | 0 | 55% |
| L4, one model awake, re-run | all_qwen | batched | 1 | 353 | 0.113 | 0.155 | 0.73 | 0.664 | 0 | 54% |
| L4, one model awake, re-run | mixed | batched | 1 | 445 | 0.142 | 0.123 | 1.15 | 0.648 | 1 | 54% |
| L4, one model awake, re-run | moa | batched | 1 | 1253 | 0.399 | 0.248 | 1.61 | 0.553 | 3 | 47% |
| L4, one model awake, FP8 KV cache | all_llama | batched | 1 | 411 | 0.131 | 0.093 | 1.41 | 0.606 | 0 | 55% |
| L4, one model awake, FP8 KV cache | all_qwen | batched | 1 | 650 | 0.207 | 0.176 | 1.18 | 0.000 | 0 | 54% |
| L4, one model awake, FP8 KV cache | mixed | batched | 1 | 627 | 0.200 | 0.142 | 1.41 | 0.288 | 1 | 54% |
| L4, one model awake, FP8 KV cache | moa | batched | 1 | 1364 | 0.435 | 0.270 | 1.61 | 0.194 | 3 | 45% |
| L4, Llama alone | all_llama | batched | 3 | 409 ± 2 | 0.130 | 0.093 | 1.40 | 0.656 | 0 | 55% |
| RTX PRO 6000, both awake | all_llama | batched | 3 | 70 ± 1 | 0.088 | 0.093 | 0.95 | 0.651 | 0 | 55% |
| RTX PRO 6000, both awake | all_llama | naive | 1 | 826 | 1.032 | 0.093 | 11.13 | 0.658 | 0 | 55% |
| RTX PRO 6000, both awake | all_qwen | batched | 3 | 61 ± 0 | 0.076 | 0.154 | 0.49 | 0.661 | 0 | 54% |
| RTX PRO 6000, both awake | all_qwen | naive | 1 | 762 | 0.952 | 0.154 | 6.16 | 0.666 | 0 | 54% |
| RTX PRO 6000, both awake | mixed | batched | 3 | 64 ± 1 | 0.079 | 0.123 | 0.65 | 0.652 | 0 | 54% |
| RTX PRO 6000, both awake | mixed | naive | 1 | 781 | 0.976 | 0.123 | 7.93 | 0.659 | 0 | 54% |
| RTX PRO 6000, both awake | moa | batched | 3 | 149 ± 1 | 0.187 | 0.248 | 0.75 | 0.537 | 0 | 47% |
| RTX PRO 6000, both awake | moa | naive | 1 | 1816 | 2.270 | 0.248 | 9.16 | 0.547 | 0 | 47% |
| RTX PRO 6000, both awake, L4-size KV cache | all_llama | batched | 3 | 96 ± 1 | 0.121 | 0.093 | 1.30 | 0.644 | 0 | 55% |
| RTX PRO 6000, both awake, L4-size KV cache | all_qwen | batched | 3 | 61 ± 0 | 0.077 | 0.154 | 0.50 | 0.660 | 0 | 54% |
| RTX PRO 6000, both awake, L4-size KV cache | mixed | batched | 3 | 77 ± 0 | 0.096 | 0.123 | 0.78 | 0.647 | 0 | 54% |
| RTX PRO 6000, both awake, L4-size KV cache | moa | batched | 3 | 218 ± 2 | 0.273 | 0.248 | 1.10 | 0.526 | 0 | 47% |

Kendall tau, API vs GPU cost, L4, one model awake, batched: 0.00 over 4 plans  
Kendall tau, API vs GPU cost, L4, one model awake, naive: 0.33 over 4 plans  
Kendall tau, API vs GPU cost, L4, one model awake, re-run, batched: 0.00 over 4 plans  
Kendall tau, API vs GPU cost, RTX PRO 6000, both awake, batched: 0.00 over 4 plans  
Kendall tau, API vs GPU cost, RTX PRO 6000, both awake, naive: 0.00 over 4 plans  
Kendall tau, API vs GPU cost, RTX PRO 6000, both awake, L4-size KV cache, batched: 0.00 over 4 plans  

KV cache (tokens, vLLM logs): L4, one model awake: llama 9,040, qwen 33,024; L4, one model awake, re-run: llama 9,040, qwen 33,024; L4, one model awake, FP8 KV cache: llama 12,416, qwen 52,832; L4, Llama alone: llama 21,680; RTX PRO 6000, both awake: llama 200,752, qwen 469,104; RTX PRO 6000, both awake, L4-size KV cache: llama 9,040, qwen 33,024

## Two setups, batched: L4, one model awake vs. RTX PRO 6000, both awake

| Plan | API (USD) | L4 time (s) | L4 GPU (USD) | RTX time (s) | RTX GPU (USD) | Speed-up | RTX naive/batched |
|---|---|---|---|---|---|---|---|
| all_qwen | 0.155 | 349 | 0.111 | 60.6 | 0.076 | 5.8x | 12.6x |
| mixed | 0.123 | 445 | 0.142 | 63.6 | 0.079 | 7.0x | 12.3x |
| all_llama | 0.093 | 549 | 0.175 | 70.1 | 0.088 | 7.8x | 11.8x |
| moa | 0.248 | 1261 | 0.402 | 149.5 | 0.187 | 8.4x | 12.2x |

Cost of the Llama-only plan divided by the Qwen-only plan: API list price 0.60; L4, one model awake 1.57; L4, one model awake, re-run 1.54; RTX PRO 6000, both awake 1.16; RTX PRO 6000, both awake, L4-size KV cache 1.57

## Latency per request, from vLLM /metrics (mean over requests; runs that recorded it)

| Setup | Plan | Strategy | Model | Requests | TTFT (ms) | TPOT (ms) | Queue (ms) | Prefill (ms) | Decode (s) |
|---|---|---|---|---|---|---|---|---|---|
| L4, one model awake, re-run | all_llama | batched | llama | 320 | 8529 | 78.5 | 7955.6 | 490 | 17.44 |
| L4, one model awake, re-run | all_qwen | batched | qwen | 320 | 576 | 73.1 | 80.1 | 413 | 15.74 |
| L4, one model awake, re-run | mixed | batched | llama | 160 | 8783 | 77.6 | 8205.4 | 484 | 17.33 |
| L4, one model awake, re-run | mixed | batched | qwen | 160 | 557 | 77.9 | 68.3 | 398 | 15.08 |
| L4, one model awake, re-run | moa | batched | llama | 320 | 21644 | 76.2 | 21029.4 | 528 | 21.09 |
| L4, one model awake, re-run | moa | batched | qwen | 320 | 567 | 74.4 | 69.5 | 407 | 15.74 |
| RTX PRO 6000, both awake | all_llama | batched | llama | 960 | 99 | 13.8 | 0.0 | 82 | 3.08 |
| RTX PRO 6000, both awake | all_llama | naive | llama | 320 | 42 | 11.4 | 0.0 | 33 | 2.54 |
| RTX PRO 6000, both awake | all_qwen | batched | qwen | 960 | 92 | 12.9 | 0.0 | 77 | 2.69 |
| RTX PRO 6000, both awake | all_qwen | naive | qwen | 320 | 40 | 10.8 | 0.0 | 31 | 2.34 |
| RTX PRO 6000, both awake | mixed | batched | llama | 480 | 102 | 13.8 | 0.0 | 86 | 3.10 |
| RTX PRO 6000, both awake | mixed | batched | qwen | 480 | 88 | 13.1 | 0.0 | 74 | 2.61 |
| RTX PRO 6000, both awake | mixed | naive | llama | 160 | 41 | 11.4 | 0.0 | 37 | 2.56 |
| RTX PRO 6000, both awake | mixed | naive | qwen | 160 | 40 | 10.8 | 0.0 | 36 | 2.23 |
| RTX PRO 6000, both awake | moa | batched | llama | 960 | 112 | 14.1 | 0.3 | 95 | 4.06 |
| RTX PRO 6000, both awake | moa | batched | qwen | 960 | 91 | 13.0 | 0.0 | 76 | 2.71 |
| RTX PRO 6000, both awake | moa | naive | llama | 320 | 47 | 11.4 | 0.0 | 44 | 3.25 |
| RTX PRO 6000, both awake | moa | naive | qwen | 320 | 40 | 10.8 | 0.0 | 36 | 2.34 |
| RTX PRO 6000, both awake, L4-size KV cache | all_llama | batched | llama | 960 | 1499 | 13.5 | 1408.0 | 75 | 3.03 |
| RTX PRO 6000, both awake, L4-size KV cache | all_qwen | batched | qwen | 960 | 89 | 12.9 | 0.0 | 74 | 2.73 |
| RTX PRO 6000, both awake, L4-size KV cache | mixed | batched | llama | 480 | 1520 | 13.5 | 1429.0 | 75 | 3.02 |
| RTX PRO 6000, both awake, L4-size KV cache | mixed | batched | qwen | 480 | 88 | 13.1 | 0.0 | 73 | 2.61 |
| RTX PRO 6000, both awake, L4-size KV cache | moa | batched | llama | 960 | 3800 | 13.3 | 3704.4 | 81 | 3.72 |
| RTX PRO 6000, both awake, L4-size KV cache | moa | batched | qwen | 960 | 90 | 12.9 | 0.0 | 75 | 2.74 |

## Abacus (results/cuad-25-pz-*, pz_runs.jsonl), execution phase

| Experiment | Setup | Policy | Plan | Chunks | Cost at given prices (USD) | Time (s) | GPU (USD) | Ratio | F1 | Output tokens | Truncated | Parse errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cuad-25-pz-full | L4, one model awake | maxquality | MoA qwen -> qwen | 160 | 0.527 | 2591 | 0.826 | 1.57 | 0.684 | 363948 | 7 | 33 |
| cuad-25-pz-full | L4, one model awake | mincost | single llama | 160 | 0.267 | 4221 | 1.345 | 5.05 | 0.539 | 290103 | 44 | 55 |
| cuad-25-pz-full | L4, one model awake | mintime | single llama | 160 | 0.272 | 4482 | 1.428 | 5.24 | 0.536 | 290583 | 47 | 55 |
| cuad-25-pz-gpu | L4, one model awake | mincost | single llama | 160 | 0.706 | 3717 | 1.185 | 1.68 | 0.528 | 254345 | 29 | 39 |
| cuad-25-pz-pilot | L4, one model awake | maxquality | MoA qwen -> qwen | 20 | 0.066 | 399 | 0.127 | 1.92 | 0.517 | 91127 | None | 16 |
| cuad-25-pz-pilot | L4, one model awake | mincost | MoA llama -> qwen | 20 | 0.056 | 1121 | 0.357 | 6.39 | 0.460 | 117360 | None | 27 |
| cuad-25-pz-colocated | RTX PRO 6000, both awake | maxquality | MoA qwen -> qwen | 160 | 0.525 | 465 | 0.581 | 1.11 | 0.720 | 359319 | 1 | 28 |
| cuad-25-pz-colocated | RTX PRO 6000, both awake | mincost | single llama | 160 | 0.244 | 438 | 0.547 | 2.24 | 0.541 | 269858 | 41 | 45 |
| cuad-25-pz-colocated | RTX PRO 6000, both awake | mintime | single llama | 160 | 0.305 | 562 | 0.703 | 2.31 | 0.517 | 366353 | 66 | 68 |

MinCost plan relative to the MaxQuality plan (same experiment, API prices):

| Setup | API cost | GPU cost | F1 MinCost | F1 MaxQuality |
|---|---|---|---|---|
| L4, one model awake | -49% | +63% | 0.539 | 0.684 |
| RTX PRO 6000, both awake | -53% | -6% | 0.541 | 0.720 |
