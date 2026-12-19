status: OK
| model | test | n GPU | A t/s (median) | B t/s (median) | B/A median | B/A min | B/A max |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3-4B-Q8_0 | tg128@d4096 kv=q8_0 | 4 | 10.61 | 12.48 | +17.6% | +17.1% | +18.1% |
| Qwen3-8B-Q4_K_M | tg128@d4096 kv=q8_0 | 4 | 7.93 | 8.92 | +12.7% | +12.3% | +13.0% |
| Qwen3.6-35B-A3B-UD-Q4_K_XL | tg128@d4096 kv=q8_0 | 2 | 12.85 | 14.01 | +9.0% | +7.2% | +10.9% |
| Qwen_Qwen3-8B-Q4_0 | tg128@d4096 kv=q8_0 | 4 | 9.32 | 10.73 | +15.3% | +14.9% | +15.6% |
| TheBloke_TinyLlama-1.1B-Chat-v1.0-GGUF_tinyllama-1.1b-chat-v1.0.Q4_K_M | tg128@d4096 kv=q8_0 | 4 | 45.12 | 44.96 | +0.1% | -1.7% | +1.2% |

per GPU B/A:
- Qwen3-4B-Q8_0 tg128@d4096 kv=q8_0: g10:+17.6% g14:+17.1% g2:+17.6% g6:+18.1%
- Qwen3-8B-Q4_K_M tg128@d4096 kv=q8_0: g10:+12.5% g14:+13.0% g2:+12.3% g6:+13.0%
- Qwen3.6-35B-A3B-UD-Q4_K_XL tg128@d4096 kv=q8_0: q12131415:+7.2% q4567:+10.9%
- Qwen_Qwen3-8B-Q4_0 tg128@d4096 kv=q8_0: g10:+15.5% g14:+15.2% g2:+14.9% g6:+15.6%
- TheBloke_TinyLlama-1.1B-Chat-v1.0-GGUF_tinyllama-1.1b-chat-v1.0.Q4_K_M tg128@d4096 kv=q8_0: g10:-0.2% g14:+0.4% g2:-1.7% g6:+1.2%
