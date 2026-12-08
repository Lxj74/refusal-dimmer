#!/usr/bin/env python3
"""Step 2. Find the refusal direction at every layer: mean(harmful) - mean(harmless),
with the harmless mean projected out (the step that keeps collateral damage low)."""
from safetensors.torch import save_file
from dimmer.common import *

banner("STEP 2  FIND THE DIRECTION",
       f"{N} harmful (AdvBench) + {N} harmless (Alpaca) prompts, last-token residual after every layer")
harm, safe = load_prompts()
tok, model, _ = load_model()
L = len(layer_list(model))
t = time.time()
ha = last_token_acts(model, tok, harm["derive"], range(L))
sa = last_token_acts(model, tok, safe["derive"], range(L))
console.print(f"captured {2*N} x {L} residual vectors in {time.time()-t:.1f}s\n")

console.print("[head]layer  cos(raw dir, harmless mean)  cos(after projection)  separation[/]")
dirs, rows = {}, []
for l in range(L):
    raw = refusal_direction(ha[l], sa[l], project_harmless=False)
    proj = refusal_direction(ha[l], sa[l], project_harmless=True)
    u = F.normalize(sa[l].mean(0), dim=0)
    ph, ps = ha[l] @ proj, sa[l] @ proj
    sep = ((ph.mean() - ps.mean()) / torch.cat([ph, ps]).std()).item()  # gap in std units
    dirs[f"layer_{l}"] = proj.contiguous()
    rows.append({"layer": l, "cos_raw": torch.dot(raw, u).item(),
                 "cos_proj": torch.dot(proj, u).item(), "sep": sep})
smax = max(r["sep"] for r in rows)
for r in rows:
    c = "warn" if abs(r["cos_raw"]) > 0.3 else "dim"
    console.print(f"  {r['layer']:>3}   [{c}]{r['cos_raw']:+.3f}[/]                       "
                  f"{r['cos_proj']:+.3f}               [ok]{bar(r['sep']/smax, 28)}[/] {r['sep']:.2f}")
save_file(dirs, str(OUT / "directions.safetensors"))
save_json("directions.json", rows)
best = max(rows, key=lambda r: r["sep"])
console.print(f"\ncleanest split at layer [hi]{best['layer']}[/] ({best['sep']:.2f} std apart). "
              f"[dim]Separation is not the pick: step 3 tests what each layer actually does.[/]")
