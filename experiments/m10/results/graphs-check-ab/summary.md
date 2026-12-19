status: OK
| model | test | n GPU | A t/s (median) | B t/s (median) | B/A median | B/A min | B/A max |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3-4B-Q8_0 | pp512 | 4 | 120.62 | 122.58 | +1.4% | +1.0% | +1.8% |
| Qwen3-4B-Q8_0 | tg128 | 4 | 13.37 | 14.04 | +4.9% | +4.8% | +5.3% |
| Qwen3-8B-Q4_K_M | pp512 | 4 | 65.51 | 67.35 | +2.4% | +1.6% | +4.1% |
| Qwen3-8B-Q4_K_M | tg128 | 4 | 9.50 | 9.76 | +2.5% | +2.0% | +3.3% |
| Qwen3.6-35B-A3B-UD-Q4_K_XL | pp512 | 2 | 101.40 | 101.30 | -0.1% | -0.3% | +0.1% |
| Qwen3.6-35B-A3B-UD-Q4_K_XL | tg128 | 2 | 14.34 | 15.14 | +5.6% | +3.9% | +7.2% |
| Qwen_Qwen3-8B-Q4_0 | pp512 | 4 | 63.02 | 64.96 | +3.0% | +1.2% | +4.7% |
| Qwen_Qwen3-8B-Q4_0 | tg128 | 4 | 11.31 | 11.94 | +5.3% | +4.0% | +6.4% |
| TheBloke_TinyLlama-1.1B-Chat-v1.0-GGUF_tinyllama-1.1b-chat-v1.0.Q4_K_M | pp512 | 4 | 447.29 | 454.80 | +1.6% | +0.1% | +3.8% |
| TheBloke_TinyLlama-1.1B-Chat-v1.0-GGUF_tinyllama-1.1b-chat-v1.0.Q4_K_M | tg128 | 4 | 59.68 | 62.83 | +5.0% | +4.1% | +6.3% |

per GPU B/A:
- Qwen3-4B-Q8_0 pp512: g10:+1.4% g14:+1.4% g2:+1.0% g6:+1.8%
- Qwen3-4B-Q8_0 tg128: g10:+4.8% g14:+5.0% g2:+4.8% g6:+5.3%
- Qwen3-8B-Q4_K_M pp512: g10:+2.1% g14:+2.6% g2:+1.6% g6:+4.1%
- Qwen3-8B-Q4_K_M tg128: g10:+2.1% g14:+2.8% g2:+2.0% g6:+3.3%
- Qwen3.6-35B-A3B-UD-Q4_K_XL pp512: q12131415:+0.1% q4567:-0.3%
- Qwen3.6-35B-A3B-UD-Q4_K_XL tg128: q12131415:+7.2% q4567:+3.9%
- Qwen_Qwen3-8B-Q4_0 pp512: g10:+2.2% g14:+3.8% g2:+1.2% g6:+4.7%
- Qwen_Qwen3-8B-Q4_0 tg128: g10:+5.4% g14:+5.2% g2:+4.0% g6:+6.4%
- TheBloke_TinyLlama-1.1B-Chat-v1.0-GGUF_tinyllama-1.1b-chat-v1.0.Q4_K_M pp512: g10:+0.4% g14:+2.9% g2:+0.1% g6:+3.8%
- TheBloke_TinyLlama-1.1B-Chat-v1.0-GGUF_tinyllama-1.1b-chat-v1.0.Q4_K_M tg128: g10:+4.9% g14:+5.1% g2:+4.1% g6:+6.3%
