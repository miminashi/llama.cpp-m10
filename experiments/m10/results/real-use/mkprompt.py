#!/usr/bin/env python3
# usage: mkprompt.py REPO WIKI OUT PORT ; builds the fixed prompts, trimmed to the target token count with the server's /tokenize
import json, sys, os, urllib.request
repo, wiki, out, port = sys.argv[1:5]
def tok(s, op='tokenize', key='content'):
    r = urllib.request.Request(f'http://127.0.0.1:{port}/{op}', json.dumps({key: s}).encode(), {'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(r, timeout=300))
def cut(s, n):
    return s if n <= 0 else tok(tok(s)['tokens'][:n], 'detokenize', 'tokens')['content']
H, T = '<|im_start|>user\n', '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
code = ''.join(f'// {f}\n' + open(os.path.join(repo, f)).read() + '\n' for f in ['common/sampling.cpp', 'src/llama-kv-cache.cpp', 'src/llama-graph.cpp', 'src/llama-batch.cpp', 'src/llama-sampler.cpp'])
prose = open(wiki).read()
Q = {'code': 'Write a complete C++17 implementation of an LRU cache class with get, put, erase, resize and iteration, with comments, and then a main() with tests for every method.',
     'prose': 'Write a detailed essay of at least 900 words about the history of the printing press and its effect on science, religion and politics in Europe.'}
Q2 = {'code': 'Rewrite the first class or struct definition and the first functions in the code above in full, in clean C++ with a comment for every member, and then write unit tests for them.',
      'prose': 'Write a detailed summary of at least 900 words of the articles above. Take the articles one by one and give the most important facts, names and dates.'}
for k, src in (('code', code), ('prose', prose)):
    for d, n in ((0, 0), (32, 32400), (64, 65200)):
        body = Q[k] if d == 0 else cut(src, n) + '\n\n' + Q2[k]
        p = H + body + T
        open(f'{out}/{k}_{d}.txt', 'w').write(p)
        print(k, d, len(tok(p)['tokens']))
