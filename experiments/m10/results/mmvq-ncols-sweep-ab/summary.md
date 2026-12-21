status: OK
| model | test | n GPU | A t/s (median) | B t/s (median) | B/A median | B/A min | B/A max |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3-4B-Q8_0 | pp2 | 2 | 23.04 | 26.04 | +13.0% | +12.9% | +13.1% |
| Qwen3-4B-Q8_0 | pp4 | 2 | 32.97 | 41.29 | +25.3% | +25.2% | +25.3% |
| Qwen3-4B-Q8_0 | pp512 | 2 | 125.03 | 124.89 | -0.1% | -0.4% | +0.2% |
| Qwen3-4B-Q8_0 | pp8 | 2 | 40.79 | 50.48 | +23.7% | +23.7% | +23.8% |
| Qwen3-4B-Q8_0 | tg128 | 2 | 14.15 | 14.13 | -0.1% | -0.3% | +0.0% |
| Qwen3-8B-Q4_K_M | pp2 | 2 | 12.35 | 13.95 | +13.0% | +12.6% | +13.3% |
| Qwen3-8B-Q4_K_M | pp4 | 2 | 16.17 | 17.57 | +8.7% | +8.0% | +9.5% |
| Qwen3-8B-Q4_K_M | pp512 | 2 | 69.17 | 68.22 | -1.4% | -1.5% | -1.2% |
| Qwen3-8B-Q4_K_M | pp8 | 2 | 17.41 | 18.42 | +5.8% | +5.6% | +6.0% |
| Qwen3-8B-Q4_K_M | tg128 | 2 | 9.96 | 9.93 | -0.3% | -0.7% | +0.1% |
| Qwen3.6-35B-A3B-UD-Q4_K_XL | pp2 | 1 | 23.10 | 25.98 | +12.5% | +12.5% | +12.5% |
| Qwen3.6-35B-A3B-UD-Q4_K_XL | pp4 | 1 | 30.44 | 36.70 | +20.6% | +20.6% | +20.6% |
| Qwen3.6-35B-A3B-UD-Q4_K_XL | pp512 | 1 | 101.17 | 103.55 | +2.4% | +2.4% | +2.4% |
| Qwen3.6-35B-A3B-UD-Q4_K_XL | pp8 | 1 | 34.13 | 40.98 | +20.0% | +20.0% | +20.0% |
| Qwen3.6-35B-A3B-UD-Q4_K_XL | tg128 | 1 | 16.89 | 16.68 | -1.2% | -1.2% | -1.2% |
| Qwen_Qwen3-8B-Q4_0 | pp2 | 2 | 16.03 | 19.22 | +19.9% | +18.9% | +20.9% |
| Qwen_Qwen3-8B-Q4_0 | pp4 | 2 | 20.76 | 24.33 | +17.2% | +16.3% | +18.1% |
| Qwen_Qwen3-8B-Q4_0 | pp512 | 2 | 66.12 | 66.06 | -0.1% | -0.7% | +0.5% |
| Qwen_Qwen3-8B-Q4_0 | pp8 | 2 | 23.75 | 27.62 | +16.3% | +15.6% | +17.0% |
| Qwen_Qwen3-8B-Q4_0 | tg128 | 2 | 12.06 | 12.05 | -0.1% | -0.3% | +0.1% |
| TheBloke_TinyLlama-1.1B-Chat-v1.0-GGUF_tinyllama-1.1b-chat-v1.0.Q4_K_M | pp2 | 2 | 72.18 | 82.92 | +15.5% | +4.5% | +26.5% |
| TheBloke_TinyLlama-1.1B-Chat-v1.0-GGUF_tinyllama-1.1b-chat-v1.0.Q4_K_M | pp4 | 2 | 99.68 | 108.99 | +9.3% | +9.0% | +9.7% |
| TheBloke_TinyLlama-1.1B-Chat-v1.0-GGUF_tinyllama-1.1b-chat-v1.0.Q4_K_M | pp512 | 2 | 467.05 | 466.58 | -0.1% | -1.5% | +1.2% |
| TheBloke_TinyLlama-1.1B-Chat-v1.0-GGUF_tinyllama-1.1b-chat-v1.0.Q4_K_M | pp8 | 2 | 112.44 | 124.34 | +10.6% | +9.6% | +11.6% |
| TheBloke_TinyLlama-1.1B-Chat-v1.0-GGUF_tinyllama-1.1b-chat-v1.0.Q4_K_M | tg128 | 2 | 62.92 | 62.95 | +0.0% | +0.0% | +0.1% |

per GPU B/A:
- Qwen3-4B-Q8_0 pp2: g10:+12.9% g14:+13.1%
- Qwen3-4B-Q8_0 pp4: g10:+25.2% g14:+25.3%
- Qwen3-4B-Q8_0 pp512: g10:-0.4% g14:+0.2%
- Qwen3-4B-Q8_0 pp8: g10:+23.7% g14:+23.8%
- Qwen3-4B-Q8_0 tg128: g10:-0.3% g14:+0.0%
- Qwen3-8B-Q4_K_M pp2: g10:+12.6% g14:+13.3%
- Qwen3-8B-Q4_K_M pp4: g10:+8.0% g14:+9.5%
- Qwen3-8B-Q4_K_M pp512: g10:-1.5% g14:-1.2%
- Qwen3-8B-Q4_K_M pp8: g10:+5.6% g14:+6.0%
- Qwen3-8B-Q4_K_M tg128: g10:-0.7% g14:+0.1%
- Qwen3.6-35B-A3B-UD-Q4_K_XL pp2: q891011:+12.5%
- Qwen3.6-35B-A3B-UD-Q4_K_XL pp4: q891011:+20.6%
- Qwen3.6-35B-A3B-UD-Q4_K_XL pp512: q891011:+2.4%
- Qwen3.6-35B-A3B-UD-Q4_K_XL pp8: q891011:+20.0%
- Qwen3.6-35B-A3B-UD-Q4_K_XL tg128: q891011:-1.2%
- Qwen_Qwen3-8B-Q4_0 pp2: g10:+18.9% g14:+20.9%
- Qwen_Qwen3-8B-Q4_0 pp4: g10:+16.3% g14:+18.1%
- Qwen_Qwen3-8B-Q4_0 pp512: g10:-0.7% g14:+0.5%
- Qwen_Qwen3-8B-Q4_0 pp8: g10:+15.6% g14:+17.0%
- Qwen_Qwen3-8B-Q4_0 tg128: g10:-0.3% g14:+0.1%
- TheBloke_TinyLlama-1.1B-Chat-v1.0-GGUF_tinyllama-1.1b-chat-v1.0.Q4_K_M pp2: g10:+26.5% g14:+4.5%
- TheBloke_TinyLlama-1.1B-Chat-v1.0-GGUF_tinyllama-1.1b-chat-v1.0.Q4_K_M pp4: g10:+9.7% g14:+9.0%
- TheBloke_TinyLlama-1.1B-Chat-v1.0-GGUF_tinyllama-1.1b-chat-v1.0.Q4_K_M pp512: g10:-1.5% g14:+1.2%
- TheBloke_TinyLlama-1.1B-Chat-v1.0-GGUF_tinyllama-1.1b-chat-v1.0.Q4_K_M pp8: g10:+9.6% g14:+11.6%
- TheBloke_TinyLlama-1.1B-Chat-v1.0-GGUF_tinyllama-1.1b-chat-v1.0.Q4_K_M tg128: g10:+0.0% g14:+0.1%
