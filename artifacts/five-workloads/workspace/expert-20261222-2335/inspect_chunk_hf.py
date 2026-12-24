"""Preserve the upstream exception and report the exact FX/DTensor conflict."""
import os
import sys
import traceback
from pathlib import Path
import torch
import ap_chunk_hf as ap_run

def report(exc):
    for frame,line in traceback.walk_tb(exc.__traceback__):
        loc=frame.f_locals
        if frame.f_code.co_name=="get_placement_options_for_node":
            node=loc["node"]
            print("FX",node.format_node(),flush=True)
            Path(sys.argv[1],"failure-graph.py").write_text(node.graph.python_code("self").src)
            for x in node.all_input_nodes:
                print("input",x.name,repr(x.meta.get("val")),flush=True)
            print("outputs",repr(node.meta.get("val")),flush=True)
        if frame.f_code.co_name=="propagate_tensor_meta":
            print("op",loc["op"],"spec",loc["ospec"].tensor_meta,"actual",loc["tm"],flush=True)
            print("all metadata",repr(loc["new_tensor_meta"]),flush=True)
            print("all specs",[(s.tensor_meta if s else None) for s in loc["strat"].output_specs],flush=True)
        if frame.f_code.co_name=="sdpa_attention_forward":
            for k in ("query","key","value","attention_mask"):
                t=loc.get(k)
                print("SDPA",k,None if t is None else (tuple(t.shape),t.dtype),flush=True)
try:
    if Path.cwd().name=="decode":
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        torch.nn.attention.activate_flash_attention_impl("FA3")
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
            print("enabled",torch.nn.attention.current_flash_attention_impl(),torch.backends.cuda.cudnn_sdp_enabled(),flush=True)
            ap_run.main()
    else:
        ap_run.main()
except Exception as exc:
    if not int(os.environ["LOCAL_RANK"]):
        report(exc)
    raise
