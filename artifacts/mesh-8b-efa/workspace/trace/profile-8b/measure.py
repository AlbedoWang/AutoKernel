"""Full-step captures. Reset to identical state outside timed regions, use both adjacent inputs."""
import json, torch, time
import torch.distributed as dist
from trainstep import Adam
from proto.ir_study.h100_anchor.training import _log
from proto.ir_study.h100_anchor.execute import capture

loss_end=torch.cuda.Event(enable_timing=True,external=True)

def measure(label,body,items,read,ids,tok,labels,symm):
    S=tok.numel()
    def feed(i):
        tok.copy_(ids[i*S:i*S+S])
        labels.copy_(ids[i*S+1:i*S+S+1])
    loss=body()
    torch.cuda.synchronize()
    if symm.check_err() or not torch.isfinite(loss).all():
        raise ValueError('initial body')
    _log("initial",loss.item(),torch.cuda.mem_get_info())
    torch.cuda.empty_cache()
    opt=Adam(items)
    opt.update()
    opt.reset()
    torch.cuda.empty_cache()
    result=torch.empty((),device='cuda')
    # External events stay at the same boundaries on every capture.
    split=torch.cuda.Event(enable_timing=True,external=True)
    def step():
        loss=body()
        result.copy_(loss.reshape(()))
        split.record()
        opt.update()
    dist.barrier()
    graph=capture(step)
    start=torch.cuda.Event(enable_timing=True)
    stop=torch.cuda.Event(enable_timing=True)
    def pair():
        opt.reset()
        rows=[]
        for i in range(2):
            feed(i)
            torch.cuda.synchronize()
            dist.barrier()
            begin=time.perf_counter()
            start.record()
            graph.replay()
            stop.record()
            stop.synchronize()
            wall=(time.perf_counter()-begin)*1000
            dt=torch.tensor([start.elapsed_time(stop),start.elapsed_time(split),split.elapsed_time(stop),start.elapsed_time(loss_end),loss_end.elapsed_time(split),wall],device='cuda')
            all_dt=torch.empty(dist.get_world_size(),6,device='cuda')
            dist.all_gather_into_tensor(all_dt.view(-1),dt)
            if symm.check_err() or not torch.isfinite(result):
                raise ValueError('timed replay')
            rows.append(dict(loss=result.item(),ranks_ms=all_dt.tolist()))
        return rows
    for _ in range(3):
        warm=pair()
    _log('warm',[r['loss'] for r in warm])
    from proto.ir_study.h100_anchor.native_baselines.gate import profile
    opt.reset()
    feed(0)
    profile(graph, replays=1)
    assert torch.isfinite(result) and not symm.check_err()
    _log("profile complete",label,result.item())
