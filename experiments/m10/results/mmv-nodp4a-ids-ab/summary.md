status: OK
| model | test | n GPU | A t/s (median) | B t/s (median) | B/A median | B/A min | B/A max |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3-4B-Q8_0 | pp512 | 4 | 122.46 | 122.82 | +0.0% | -0.2% | +0.7% |
| Qwen3-4B-Q8_0 | tg128 | 4 | 14.06 | 14.05 | -0.1% | -0.3% | +0.1% |
| Qwen3-8B-Q4_K_M | pp512 | 4 | 67.01 | 67.40 | -0.1% | -0.2% | +1.2% |
| Qwen3-8B-Q4_K_M | tg128 | 4 | 9.74 | 9.79 | -0.0% | -0.1% | +1.0% |
| Qwen3.6-35B-A3B-UD-Q4_K_XL | pp512 | 2 | 101.33 | 101.36 | +0.0% | -0.3% | +0.3% |
| Qwen3.6-35B-A3B-UD-Q4_K_XL | tg128 | 2 | 15.20 | 16.80 | +10.5% | +9.4% | +11.7% |
| Qwen_Qwen3-8B-Q4_0 | pp512 | 4 | 64.65 | 64.96 | +0.1% | -0.5% | +1.4% |
| Qwen_Qwen3-8B-Q4_0 | tg128 | 4 | 11.91 | 11.95 | -0.1% | -0.4% | +1.2% |
| TheBloke_TinyLlama-1.1B-Chat-v1.0-GGUF_tinyllama-1.1b-chat-v1.0.Q4_K_M | pp512 | 4 | 453.93 | 454.27 | -0.1% | -1.2% | +2.0% |
| TheBloke_TinyLlama-1.1B-Chat-v1.0-GGUF_tinyllama-1.1b-chat-v1.0.Q4_K_M | tg128 | 4 | 62.70 | 62.84 | -0.0% | -0.8% | +0.9% |

per GPU B/A:
- Qwen3-4B-Q8_0 pp512: g10:-0.1% g14:+0.1% g2:-0.2% g6:+0.7%
- Qwen3-4B-Q8_0 tg128: g10:-0.3% g14:+0.0% g2:-0.1% g6:+0.1%
- Qwen3-8B-Q4_K_M pp512: g10:-0.0% g14:-0.1% g2:-0.2% g6:+1.2%
- Qwen3-8B-Q4_K_M tg128: g10:-0.1% g14:-0.0% g2:-0.1% g6:+1.0%
- Qwen3.6-35B-A3B-UD-Q4_K_XL pp512: q12131415:+0.3% q4567:-0.3%
- Qwen3.6-35B-A3B-UD-Q4_K_XL tg128: q12131415:+11.7% q4567:+9.4%
- Qwen_Qwen3-8B-Q4_0 pp512: g10:-0.4% g14:+0.5% g2:-0.5% g6:+1.4%
- Qwen_Qwen3-8B-Q4_0 tg128: g10:-0.3% g14:+0.1% g2:-0.4% g6:+1.2%
- TheBloke_TinyLlama-1.1B-Chat-v1.0-GGUF_tinyllama-1.1b-chat-v1.0.Q4_K_M pp512: g10:-1.2% g14:+0.7% g2:-0.9% g6:+2.0%
- TheBloke_TinyLlama-1.1B-Chat-v1.0-GGUF_tinyllama-1.1b-chat-v1.0.Q4_K_M tg128: g10:-0.1% g14:+0.0% g2:-0.8% g6:+0.9%
