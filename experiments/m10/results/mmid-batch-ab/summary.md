status: OK
| model | test | n GPU | A t/s (median) | B t/s (median) | B/A median | B/A min | B/A max |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3-4B-Q8_0 | pp4 | 4 | 32.29 | 32.38 | -0.1% | -0.2% | +0.7% |
| Qwen3-4B-Q8_0 | pp8 | 4 | 40.72 | 40.75 | -0.1% | -0.3% | +0.2% |
| Qwen3-8B-Q4_K_M | pp4 | 4 | 15.93 | 15.98 | +0.3% | -0.3% | +0.7% |
| Qwen3-8B-Q4_K_M | pp8 | 4 | 17.26 | 17.24 | +0.0% | -0.4% | +0.3% |
| Qwen3.6-35B-A3B-UD-Q4_K_XL | pp4 | 2 | 31.17 | 31.10 | -0.1% | -4.2% | +4.0% |
| Qwen3.6-35B-A3B-UD-Q4_K_XL | pp8 | 2 | 27.46 | 35.21 | +28.4% | +22.9% | +33.9% |
| Qwen_Qwen3-8B-Q4_0 | pp4 | 4 | 20.49 | 20.45 | -0.2% | -0.3% | +0.2% |
| Qwen_Qwen3-8B-Q4_0 | pp8 | 4 | 23.52 | 23.47 | -0.2% | -0.4% | +0.2% |
| TheBloke_TinyLlama-1.1B-Chat-v1.0-GGUF_tinyllama-1.1b-chat-v1.0.Q4_K_M | pp4 | 4 | 94.69 | 92.94 | -1.2% | -10.6% | +8.4% |
| TheBloke_TinyLlama-1.1B-Chat-v1.0-GGUF_tinyllama-1.1b-chat-v1.0.Q4_K_M | pp8 | 4 | 111.60 | 111.37 | -0.2% | -0.6% | +0.1% |

per GPU B/A:
- Qwen3-4B-Q8_0 pp4: g10:+0.7% g14:-0.1% g2:-0.2% g6:-0.2%
- Qwen3-4B-Q8_0 pp8: g10:-0.1% g14:-0.3% g2:-0.1% g6:+0.2%
- Qwen3-8B-Q4_K_M pp4: g10:-0.0% g14:+0.7% g2:-0.3% g6:+0.6%
- Qwen3-8B-Q4_K_M pp8: g10:-0.4% g14:+0.3% g2:-0.1% g6:+0.2%
- Qwen3.6-35B-A3B-UD-Q4_K_XL pp4: q12131415:-4.2% q4567:+4.0%
- Qwen3.6-35B-A3B-UD-Q4_K_XL pp8: q12131415:+22.9% q4567:+33.9%
- Qwen_Qwen3-8B-Q4_0 pp4: g10:-0.1% g14:+0.2% g2:-0.3% g6:-0.2%
- Qwen_Qwen3-8B-Q4_0 pp8: g10:+0.0% g14:+0.2% g2:-0.4% g6:-0.4%
- TheBloke_TinyLlama-1.1B-Chat-v1.0-GGUF_tinyllama-1.1b-chat-v1.0.Q4_K_M pp4: g10:+8.4% g14:-10.6% g2:+7.5% g6:-10.0%
- TheBloke_TinyLlama-1.1B-Chat-v1.0-GGUF_tinyllama-1.1b-chat-v1.0.Q4_K_M pp8: g10:-0.2% g14:+0.1% g2:-0.6% g6:-0.2%
