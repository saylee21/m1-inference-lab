| model | pp512 | pp4096 | tg64@d0 | tg64@d4096 | tg64@d16384 | ppl | gsm8k@250 |
|---|---|---|---|---|---|---|---|
| bonsai-1.7b-q2_0 | 609.4 | 523.9 | 65.3 | 43.1 | 21.2 | 15.63 | 66.8% ±3.0 (n=250) [lm-eval strict 49.2%, flexible 65.2%] |
| qwen3-1.7b-q4_k_m | 592.7 | 494.3 | 46.9 | 34.8 | 19.7 | 15.04 | 74.4% ±2.8 (n=250) [lm-eval strict 45.6%, flexible 68.4%] |
| qwen3-1.7b-q8_0 | 653.7 | 537.3 | 31.3 | 25.5 | 16.2 | 14.83 | 78.8% ±2.6 (n=250) [lm-eval strict 40.0%, flexible 72.8%] |

## GSM8K paired test (exact McNemar, final-answer grading)

| A | B | only A right | only B right | p |
|---|---|---|---|---|
| bonsai-1.7b-q2_0 | qwen3-1.7b-q4_k_m | 23 | 42 | 0.0248 |
| bonsai-1.7b-q2_0 | qwen3-1.7b-q8_0 | 13 | 43 | 7.33e-05 |
| qwen3-1.7b-q4_k_m | qwen3-1.7b-q8_0 | 18 | 29 | 0.144 |
