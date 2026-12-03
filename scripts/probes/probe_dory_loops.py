import os, time, torch
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
DORY = os.path.expanduser("~/.cache/huggingface/hub/models--nvidia--NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16/snapshots"); DORY = os.path.join(DORY, os.listdir(DORY)[0])
tok = AutoTokenizer.from_pretrained(DORY)
ids = tok("def add(a, b):\n    return a + b\n\ndef mul(a, b):\n    return", return_tensors="pt").input_ids
cfg = AutoConfig.from_pretrained(DORY, n_recurrent_loops=3)
m = AutoModelForCausalLM.from_pretrained(DORY, config=cfg, dtype=torch.bfloat16).eval()
c = m.config; rs, n_rec, n_in, n_out, total = c.n_input_layers, c.n_recurrent_layers, c.n_input_layers, c.n_output_layers, len(m.model.layers)
print(f"loaded config: n_input={n_in} n_recurrent={n_rec} n_output={n_out} n_loops={c.n_recurrent_loops} physical modules={total} num_hidden_layers(field)={c.num_hidden_layers} hidden={c.hidden_size}")
layers = m.model.layers; rs = n_in; end = n_in + n_rec
cap = {"end": [], "start": []}
h1 = layers[end-1].register_forward_hook(lambda mod,i,o: cap["end"].append((o[0] if isinstance(o,tuple) else o).detach()[:, -1].float()))
h2 = layers[rs].register_forward_pre_hook(lambda mod,args,kw: (cap["start"].append(args[0].detach()[:, -1].float().clone()), (args, kw))[1], with_kwargs=True)
with torch.no_grad(): out = m(input_ids=ids, output_hidden_states=True)
h1.remove(); h2.remove()
E = torch.stack(cap["end"]); S = torch.stack(cap["start"])
print(f"recurrent section = layers[{rs}:{end}] (last recurrent module index {end-1}); end calls={len(cap['end'])} start calls={len(cap['start'])}")
print(f"  |h| end of each loop: {[round(x.norm().item(),2) for x in E[:,0]]}   |h| start of each loop: {[round(x.norm().item(),2) for x in S[:,0]]}")
print(f"  cos(end0,end1)={torch.nn.functional.cosine_similarity(E[0,0],E[1,0],dim=0).item():.3f} cos(end1,end2)={torch.nn.functional.cosine_similarity(E[1,0],E[2,0],dim=0).item():.3f} cos(end0,end2)={torch.nn.functional.cosine_similarity(E[0,0],E[2,0],dim=0).item():.3f}")
print(f"  |end0-end1|={ (E[0,0]-E[1,0]).norm().item():.2f} |end1-end2|={(E[1,0]-E[2,0]).norm().item():.2f}  (loops converge?)")
print(f"  output_hidden_states entries={len(out.hidden_states)} (per module call incl. loops?) last-entry |h|={out.hidden_states[-1][0,-1].float().norm().item():.2f}")
# which entries of hidden_states equal the loop-end states?
hs = out.hidden_states
matches = [i for i,h in enumerate(hs) if h.shape[1]==ids.shape[1] and torch.allclose(h[0,-1].float(), E[0,0], atol=1e-3)]
print(f"  hidden_states indices matching loop-0 end state: {matches[:6]}")
# per-vocab logit scales / no final norm check
print(f"  lm_head type={type(m.lm_head).__name__} params={[(n,tuple(p.shape)) for n,p in m.lm_head.named_parameters()]}")
# injection through the loop start, at a REAL scale (state norm ~1): add a unit vector *1.0 at last position
inj = torch.randn(1,1,c.hidden_size, generator=torch.Generator().manual_seed(0)).to(torch.bfloat16); inj = inj / inj.norm() * 1.0
calls={"n":0}
def pre(mod,args,kw):
    hs=args[0].clone(); hs[:, -1:] = hs[:, -1:] + inj.to(hs.dtype); calls["n"]+=1; return (hs,)+args[1:], kw
h3 = layers[rs].register_forward_pre_hook(pre, with_kwargs=True)
with torch.no_grad(): out2 = m(input_ids=ids)
h3.remove()
base=out.logits[0,-1].float(); d=(out2.logits[0,-1].float()-base).abs().max().item()
print(f"  inject unit vector at last pos at each loop start: applied {calls['n']}x, max|dlogit|={d:.2f}, top1 {base.argmax().item()} -> {out2.logits[0,-1].argmax().item()}, logit range base=[{base.min():.1f},{base.max():.1f}]")
