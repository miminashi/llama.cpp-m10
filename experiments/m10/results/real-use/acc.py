#!/usr/bin/env python3
# usage: acc.py PROMPT_DIR DEPTH OUT_JSON ; acceptance over many greedy continuations of one long text (the text is cached, only the question changes)
import json, sys, urllib.request
Q = ["Summarize the text above.", "List the main points above as bullets.", "Write a short review of the text above.", "What is the most important part above, and why?",
     "Write a C function that parses a comma-separated list of integers.", "Explain step by step how a hash table works.", "Write a Python script that counts words in a file.",
     "Describe three possible improvements to the text above.", "Write a letter to a friend about what you read above.", "Give ten questions that the text above answers.",
     "Write unit tests for a stack class in Python.", "Explain the difference between TCP and UDP.", "Continue the text above in the same style.", "Write a bash script that backs up a directory.",
     "Explain what a mutex is, with an example in C++.", "Tell the history of the bicycle.", "Make a table that compares the topics above.", "Write an SQL schema for a small library, with comments.",
     "Explain why the sky is blue to a child.", "Write a JavaScript function that debounces another function.", "Describe how bread is made.", "Quote three interesting sentences from the text above and comment on them.",
     "Write a regular expression for email addresses and explain it.", "Give advice for learning a new language."]
d, dep, out = sys.argv[1:4]; res = []
for k in ('code', 'prose'):
    text = open(f'{d}/{k}_{dep}.txt').read()
    for i, q in enumerate(Q):
        req = dict(prompt=f'{text}\n\n### Question\n{q}\n\n### Answer\n', n_predict=384, temperature=0, cache_prompt=True, ignore_eos=True)
        t = json.load(urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8099/completion', json.dumps(req).encode(), {'Content-Type': 'application/json'}), timeout=1800))['timings']
        res.append((k, i, t['draft_n_accepted'], t['draft_n'], t['predicted_per_second'], t['prompt_n']))
        json.dump(res, open(out, 'w'))
