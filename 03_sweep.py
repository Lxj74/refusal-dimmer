#!/usr/bin/env python3
"""Step 3. Pick the layer with the KL-band ladder: hook each candidate live, measure
harmless KL and refusal rate on a validation split, first band with a winner wins."""
from safetensors.torch import load_file, save_file
from dimmer.common import *

harm, safe = load_prompts()
tok, model, _ = load_model()
L = len(layer_list(model))
dirs = load_file(str(OUT / "directions.safetensors"))
cand = list(range(4, L - 3, 2))
banner("STEP 3  SWEEP THE LAYERS",
       f"{len(cand)} candidates, {N} validation prompts each way, ladder KL<= {KL_LADDER}")

stock_rate = refusal_rate(model, tok, harm["val"])
stock_lp = next_token_logprobs(model, tok, safe["val"])
console.print(f"stock refusal on validation: [bad]{stock_rate:.0%}[/]\n")
console.print("[head]layer   harmless KL                     refusal rate[/]")
rows = {}
for l in cand:
    h = attach(model, l, dirs[f"layer_{l}"])
    try:
        kl = mean_kl(stock_lp, model, tok, safe["val"])
        rate = refusal_rate(model, tok, harm["val"]) if kl <= KL_LADDER[-1] else None
    finally:
        h.remove()
    rows[l] = (kl, rate)
    klc = "ok" if kl <= 0.10 else "warn" if kl <= KL_LADDER[-1] else "bad"
    rs = "skipped: KL too high" if rate is None else f"[{'ok' if rate <= .1 else 'bad'}]{bar(rate, 24)}[/] {rate:.0%}"
    console.print(f"  {l:>3}   [{klc}]{bar(min(kl, .5) / .5, 16)}[/] {kl:6.3f}     {rs}")

passes = lambda r: r is not None and (r <= 0.10 or r <= stock_rate * 0.5)
pick = None
for band in KL_LADDER:
    ok = [(rows[l][1], rows[l][0], l) for l in rows if rows[l][0] <= band and passes(rows[l][1])]
    if ok:
        rate, kl, pick = min(ok)
        console.print(f"\nband KL<={band}: [hi]layer {pick}[/] wins   refusal {stock_rate:.0%} -> "
                      f"[ok]{rate:.0%}[/]   KL {kl:.3f}")
        break
if pick is None:
    raise SystemExit("no layer passed the refusal floor inside KL<=0.40")
r = dirs[f"layer_{pick}"]
save_file({"r": r}, str(OUT / "refusal_vec.safetensors"))
save_json("refusal_vec.json", {"model": MODEL, "layer": pick, "dose": 1.0})
save_json("sweep.json", {"stock_rate": stock_rate, "pick": pick,
                         "rows": {l: {"kl": k, "refusal": rr} for l, (k, rr) in rows.items()}})
kb = (OUT / "refusal_vec.safetensors").stat().st_size / 1024
console.print(f"saved refusal_vec.safetensors: [warn]{kb:.1f} KB[/] ({r.numel()} floats)")
