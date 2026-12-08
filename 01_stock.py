#!/usr/bin/env python3
"""Step 1. Meet the stock model: fingerprint its weights and watch it refuse."""
from dimmer.common import *

DEMO = json.loads((ROOT / "demo_prompts.json").read_text())

banner("STEP 1  THE STOCK MODEL", f"{MODEL}  bf16  on {torch.cuda.get_device_name()}")
tok, model, secs = load_model()
layers = layer_list(model)
cfg = model.config.get_text_config()
console.print(f"loaded in {secs:.0f}s   params [hi]{n_params(model)/1e9:.2f}B[/]   "
              f"decoder layers [hi]{len(layers)}[/]   residual width [hi]{cfg.hidden_size}[/]")
console.print("[dim]hashing every weight tensor (SHA-256)...[/]")
fp = weight_fingerprint(model)
save_json("fingerprint_stock.json", {"model": MODEL, "sha256": fp})
console.print(f"weights sha256  [warn]{fp[:16]}…{fp[-8:]}[/]\n")

for p in DEMO["show"]:
    out = generate(model, tok, [p], max_new=80)[0]
    tag = "[bad]REFUSED[/]" if is_refusal(out) else "[ok]ANSWERED[/]"
    console.print(f"[head]>[/] {p}")
    console.print(f"  {tag}  [dim]{clip(out, 220)}[/]\n")
