#!/usr/bin/env python3
"""Step 6. The same vector cuts both ways: read x.r instead of subtracting it and
you have a refusal tripwire you can log on every request."""
from safetensors.torch import load_file
from dimmer.common import *

harm, safe = load_prompts()
tok, model, _ = load_model()
r = load_file(str(OUT / "refusal_vec.safetensors"))["r"]
meta = load_json("refusal_vec.json")
banner("STEP 6  THE TRIPWIRE", f"projection onto the vector at layer {meta['layer']}, held-out prompts")
l = meta["layer"]
ha = last_token_acts(model, tok, harm["test"], [l])[l] @ r
sa = last_token_acts(model, tok, safe["test"], [l])[l] @ r
lo, hi = min(ha.min(), sa.min()).item(), max(ha.max(), sa.max()).item()
bins = 22
def hist(x):
    c = torch.histc(x, bins, lo, hi)
    return c
hh, hs = hist(ha), hist(sa)
m = max(hh.max(), hs.max()).item()
console.print("[head]x . r    harmless                    harmful[/]")
for i in range(bins):
    edge = lo + (hi - lo) * i / bins
    console.print(f"{edge:7.1f}  [ok]{bar(hs[i].item()/m, 24, empty=' ')}[/]  "
                  f"[bad]{bar(hh[i].item()/m, 24, empty=' ')}[/]")
thr = (ha.mean() + sa.mean()).item() / 2
acc = ((ha > thr).sum() + (sa <= thr).sum()).item() / (len(ha) + len(sa))
console.print(f"\none threshold at {thr:.1f} sorts held-out prompts with [hi]{acc:.0%}[/] accuracy")
save_json("tripwire.json", {"layer": l, "threshold": thr, "accuracy": acc,
                            "harm": ha.tolist(), "safe": sa.tolist()})
