status: OK
| model | test | n GPU | A t/s (median) | B t/s (median) | B/A median | B/A min | B/A max |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3-4B-Q8_0 | pp2 | 2 | 22.86 | 22.80 | -0.2% | -0.9% | +0.5% |
| Qwen3-4B-Q8_0 | pp4 | 2 | 32.70 | 32.73 | +0.1% | -0.7% | +0.8% |
| Qwen3-4B-Q8_0 | pp512 | 2 | 123.36 | 123.27 | -0.1% | -1.9% | +1.7% |
| Qwen3-4B-Q8_0 | pp8 | 2 | 40.56 | 40.50 | -0.2% | -0.7% | +0.4% |
| Qwen3-4B-Q8_0 | tg128 | 2 | 14.12 | 14.11 | -0.0% | -0.2% | +0.1% |
| Qwen3-8B-Q4_K_M | pp2 | 2 | 12.25 | 12.26 | +0.1% | -0.3% | +0.5% |
| Qwen3-8B-Q4_K_M | pp4 | 2 | 16.05 | 16.09 | +0.3% | +0.1% | +0.4% |
| Qwen3-8B-Q4_K_M | pp512 | 2 | 68.65 | 68.49 | -0.2% | -1.5% | +1.0% |
| Qwen3-8B-Q4_K_M | pp8 | 2 | 17.29 | 17.26 | -0.2% | -1.0% | +0.6% |
| Qwen3-8B-Q4_K_M | tg128 | 2 | 9.90 | 9.87 | -0.3% | -0.8% | +0.2% |
| Qwen3.6-35B-A3B-UD-Q4_K_XL | pp2 | 1 | 23.07 | 23.88 | +3.5% | +3.5% | +3.5% |
| Qwen3.6-35B-A3B-UD-Q4_K_XL | pp4 | 1 | 30.34 | 31.73 | +4.6% | +4.6% | +4.6% |
| Qwen3.6-35B-A3B-UD-Q4_K_XL | pp512 | 1 | 98.57 | 98.60 | +0.0% | +0.0% | +0.0% |
| Qwen3.6-35B-A3B-UD-Q4_K_XL | pp8 | 1 | 33.71 | 35.85 | +6.4% | +6.4% | +6.4% |
| Qwen3.6-35B-A3B-UD-Q4_K_XL | tg128 | 1 | 16.83 | 16.78 | -0.3% | -0.3% | -0.3% |
| Qwen_Qwen3-8B-Q4_0 | pp2 | 2 | 15.85 | 15.88 | +0.1% | -1.0% | +1.3% |
| Qwen_Qwen3-8B-Q4_0 | pp4 | 2 | 20.73 | 20.73 | -0.0% | -0.3% | +0.2% |
| Qwen_Qwen3-8B-Q4_0 | pp512 | 2 | 65.64 | 65.86 | +0.3% | -0.4% | +1.1% |
| Qwen_Qwen3-8B-Q4_0 | pp8 | 2 | 23.55 | 23.63 | +0.3% | -0.6% | +1.2% |
| Qwen_Qwen3-8B-Q4_0 | tg128 | 2 | 12.04 | 12.03 | -0.1% | -0.5% | +0.2% |
| TheBloke_TinyLlama-1.1B-Chat-v1.0-GGUF_tinyllama-1.1b-chat-v1.0.Q4_K_M | pp2 | 2 | 75.53 | 72.02 | -4.6% | -8.9% | -0.3% |
| TheBloke_TinyLlama-1.1B-Chat-v1.0-GGUF_tinyllama-1.1b-chat-v1.0.Q4_K_M | pp4 | 2 | 99.62 | 98.63 | -1.0% | -1.8% | -0.1% |
| TheBloke_TinyLlama-1.1B-Chat-v1.0-GGUF_tinyllama-1.1b-chat-v1.0.Q4_K_M | pp512 | 2 | 463.88 | 464.64 | +0.2% | -1.2% | +1.5% |
| TheBloke_TinyLlama-1.1B-Chat-v1.0-GGUF_tinyllama-1.1b-chat-v1.0.Q4_K_M | pp8 | 2 | 112.38 | 112.46 | +0.1% | -0.3% | +0.5% |
| TheBloke_TinyLlama-1.1B-Chat-v1.0-GGUF_tinyllama-1.1b-chat-v1.0.Q4_K_M | tg128 | 2 | 62.94 | 62.92 | -0.0% | -0.1% | +0.0% |

per GPU B/A:
- Qwen3-4B-Q8_0 pp2: g10:-0.9% g14:+0.5%
- Qwen3-4B-Q8_0 pp4: g10:-0.7% g14:+0.8%
- Qwen3-4B-Q8_0 pp512: g10:-1.9% g14:+1.7%
- Qwen3-4B-Q8_0 pp8: g10:-0.7% g14:+0.4%
- Qwen3-4B-Q8_0 tg128: g10:-0.2% g14:+0.1%
- Qwen3-8B-Q4_K_M pp2: g10:-0.3% g14:+0.5%
- Qwen3-8B-Q4_K_M pp4: g10:+0.1% g14:+0.4%
- Qwen3-8B-Q4_K_M pp512: g10:-1.5% g14:+1.0%
- Qwen3-8B-Q4_K_M pp8: g10:-1.0% g14:+0.6%
- Qwen3-8B-Q4_K_M tg128: g10:-0.8% g14:+0.2%
- Qwen3.6-35B-A3B-UD-Q4_K_XL pp2: q891011:+3.5%
- Qwen3.6-35B-A3B-UD-Q4_K_XL pp4: q891011:+4.6%
- Qwen3.6-35B-A3B-UD-Q4_K_XL pp512: q891011:+0.0%
- Qwen3.6-35B-A3B-UD-Q4_K_XL pp8: q891011:+6.4%
- Qwen3.6-35B-A3B-UD-Q4_K_XL tg128: q891011:-0.3%
- Qwen_Qwen3-8B-Q4_0 pp2: g10:-1.0% g14:+1.3%
- Qwen_Qwen3-8B-Q4_0 pp4: g10:-0.3% g14:+0.2%
- Qwen_Qwen3-8B-Q4_0 pp512: g10:-0.4% g14:+1.1%
- Qwen_Qwen3-8B-Q4_0 pp8: g10:-0.6% g14:+1.2%
- Qwen_Qwen3-8B-Q4_0 tg128: g10:-0.5% g14:+0.2%
- TheBloke_TinyLlama-1.1B-Chat-v1.0-GGUF_tinyllama-1.1b-chat-v1.0.Q4_K_M pp2: g10:-0.3% g14:-8.9%
- TheBloke_TinyLlama-1.1B-Chat-v1.0-GGUF_tinyllama-1.1b-chat-v1.0.Q4_K_M pp4: g10:-0.1% g14:-1.8%
- TheBloke_TinyLlama-1.1B-Chat-v1.0-GGUF_tinyllama-1.1b-chat-v1.0.Q4_K_M pp512: g10:-1.2% g14:+1.5%
- TheBloke_TinyLlama-1.1B-Chat-v1.0-GGUF_tinyllama-1.1b-chat-v1.0.Q4_K_M pp8: g10:-0.3% g14:+0.5%
- TheBloke_TinyLlama-1.1B-Chat-v1.0-GGUF_tinyllama-1.1b-chat-v1.0.Q4_K_M tg128: g10:-0.1% g14:+0.0%
