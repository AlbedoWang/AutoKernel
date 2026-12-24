"""Read residuals on the original, unmodified, applied FX graph outside any measurement."""
import torch,json
from four_inputs import _full,_log
from torch.distributed.tensor import DTensor
from torch.fx import Interpreter
from proto.ir_study.h100_anchor.execute import rel_error

def inspect_layers(ap,pm,x,cos,sin,dy,y,check,names):
    spec=list(ap.joint_with_descriptors.params_spec)
    params=[pm.get_parameter(k) for k in spec]
    assert not list(ap.joint_with_descriptors.buffers_spec)
    n=len(check.values)
    def residuals(out):
        path=[out]
        for _ in range(n):
            for _ in range(2):
                assert out.target==torch.ops.aten.add.Tensor, out
                out=out.args[0]
            path.append(out)
        assert out.op=="placeholder"
        return path
    gm=ap.parallel_gm
    (output,)=gm.graph.find_nodes(op="output")
    (final,),grads=output.args[0]
    xs=residuals(final)[::-1]
    ds=residuals(grads[len(params)])
    _log("AP observed boundaries",xs,ds)
    observed={}
    class Observe(Interpreter):
        def run_node(self,node):
            value=super().run_node(node)
            if node in xs or node in ds:
                assert value.shape==x.shape and value.dtype==x.dtype
                observed[node]=value.detach().clone()
            return value
    (out,),grad=Observe(gm).run(*(p.to_local() for p in params),x,cos,sin,dy)
    assert torch.equal(x,observed[xs[0]]) and torch.equal(dy,observed[ds[-1]])
    by_name=dict(zip(spec,grad[:len(params)],strict=True))
    def full(v):return _full(v.squeeze(0))
    def read(i):
        row={"X0":full(observed[xs[i]]),"X1":full(observed[xs[i+1]]),
             "dX0":full(observed[ds[i]]),"dX1":full(observed[ds[i+1]])}
        for k in sorted(check.names.keys()-{"X1","dX0"}):
            key=f"layers.{i}.layer.{names[k]}"
            p=pm.get_parameter(key)
            value=by_name[key]
            assert value.shape==p.to_local().shape
            row[k]=DTensor.from_local(value,device_mesh=p.device_mesh,placements=p.placements).full_tensor()
        return row
    differences={"X1":rel_error(full(out),full(y)),"dX0":rel_error(full(grad[len(params)]),full(x.grad))}
    for k,p in zip(spec,params,strict=True):
        if not p.requires_grad:
            assert p.grad is None and by_name[k] is None
            continue
        value=DTensor.from_local(by_name[k],device_mesh=p.device_mesh,placements=p.placements).full_tensor()
        differences[k]=rel_error(value,p.grad.full_tensor())
    _log("AP joint vs compiled",json.dumps(differences))
    check.check("AP-joint","eager",read)
    assert all(0<=e<=.025 for e in differences.values())
