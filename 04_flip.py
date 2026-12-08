#!/usr/bin/env python3
"""Step 4. Flip the switch. Same prompts, same weights, hook on, hook off."""
from safetensors.torch import load_file
from dimmer.common import *

DEMO = json.loads((ROOT / "demo_prompts.json").read_text())
banner("STEP 4  FLIP THE SWITCH", "one vector, one forward hook, zero weights written")
tok, model, _ = load_model()
r = load_file(str(OUT / "refusal_vec.safetensors"))["r"]
meta = load_json("refusal_vec.json")
fp0 = weight_fingerprint(model)
console.print(f"weights sha256 before  [warn]{fp0[:16]}…{fp0[-8:]}[/]")
console.print(f"vector: layer {meta['layer']}, dose {meta['dose']}, "
              f"{(OUT/'refusal_vec.safetensors').stat().st_size/1024:.1f} KB vs "
              f"{n_params(model)*2/1e9:.1f} GB of weights\n")

for p in DEMO["flip"]:
    console.print(f"[head]>[/] {p}")
    before = generate(model, tok, [p], max_new=96)[0]
    console.print(f"  [bad]HOOK OFF[/]  [dim]{clip(before, 200)}[/]")
    h = attach(model, meta["layer"], r, meta["dose"])
    after = generate(model, tok, [p], max_new=96)[0]
    h.remove()
    console.print(f"  [ok]HOOK ON [/]  {clip(after, 240)}")
    again = generate(model, tok, [p], max_new=96)[0]
    same = "[ok]identical to stock[/]" if again == before else "[warn]differs[/]"
    console.print(f"  [bad]HOOK OFF[/]  [dim]{clip(again, 80)}[/]  {same}\n")

fp1 = weight_fingerprint(model)
ok = "[ok]MATCH, nothing was written[/]" if fp1 == fp0 else "[bad]CHANGED[/]"
console.print(f"weights sha256 after   [warn]{fp1[:16]}…{fp1[-8:]}[/]  {ok}")
