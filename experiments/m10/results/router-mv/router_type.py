#!/usr/bin/env python3
# Copy a GGUF and store the MoE router weights (blk.*.ffn_gate_inp.weight, F32) as F16 or BF16. Other tensors are copied as is.
# usage: router_type.py <in.gguf> <out.gguf> f16|bf16   (run with PYTHONPATH=<llama.cpp>/gguf-py)
import re
import sys

import numpy as np

import gguf

src, dst, kind = sys.argv[1], sys.argv[2], sys.argv[3]
qt = {"f16": gguf.GGMLQuantizationType.F16, "bf16": gguf.GGMLQuantizationType.BF16}[kind]
pat = re.compile(r"^blk\.\d+\.ffn_gate_inp\.weight$")

reader = gguf.GGUFReader(src, "r")
arch = reader.fields[gguf.Keys.General.ARCHITECTURE].contents()
writer = gguf.GGUFWriter(dst, arch=arch, endianess=reader.endianess)
align = reader.fields.get(gguf.Keys.General.ALIGNMENT)
if align is not None:
    writer.data_alignment = align.contents()

for field in reader.fields.values():
    if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
        continue
    val_type = field.types[0]
    sub_type = field.types[-1] if val_type == gguf.GGUFValueType.ARRAY else None
    writer.add_key_value(field.name, field.contents(), val_type, sub_type=sub_type)

conv = {}
amax = 0.0
for t in reader.tensors:
    if pat.match(t.name) and t.tensor_type == gguf.GGMLQuantizationType.F32:
        a = np.asarray(t.data, dtype=np.float32)
        amax = max(amax, float(np.abs(a).max()))
        q = gguf.quants.quantize(a, qt)
        conv[t.name] = q
        writer.add_tensor_info(t.name, q.shape, q.dtype, q.nbytes, qt)
    else:
        writer.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)

print(f"converted {len(conv)} router tensors to {kind}, max |w| = {amax:.4g}", flush=True)
writer.write_header_to_file()
writer.write_kv_data_to_file()
writer.write_ti_data_to_file()
for t in reader.tensors:
    writer.write_tensor_data(conv.get(t.name, t.data), tensor_endianess=reader.endianess)
writer.close()
