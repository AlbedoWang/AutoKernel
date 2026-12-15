"""print the summary fields of a check_hf_train.py JSON"""
import json
import sys

r = json.load(open(sys.argv[1]))
for k in ("trace_seconds", "n_output_specs", "outputs", "attention_heads", "recompute_evidence", "residents_traced",
          "residents_opt_stripped_current_rule", "residents_opt_stripped_rule_R1"):
    print(k, json.dumps(r.get(k), default=str)[:2500])
t = r.get("traced", {})
print(json.dumps({k: t.get(k) for k in ("ops", "by_phase", "multi_output_ops", "saved", "params", "opt_ops", "inputs",
                                         "outputs")}, default=str))
print(json.dumps(t.get("by_phase_kind_fn")))
lib = r.get("traced_library", {})
print("nomatch", lib.get("nomatch"), "noprice", lib.get("noprice"))
for k, v in (lib.get("samples") or {}).items():
    if "attention" in k or k.startswith("no"):
        print(k, v)
print(r.get("trace_error", "")[-3000:])
