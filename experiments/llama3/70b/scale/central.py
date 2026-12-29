"""Separate replay of the existing output-ready marks in Stack.stack."""
import json
import torch
import torch.distributed as dist
from proto.ir_study.h100_anchor.execute import capture

def record(step,symm,count,required):
    marks=[]
    def mark(tag):
        ev=torch.cuda.Event(enable_timing=True,external=True)
        ev.record()
        marks.append((tag,ev))
    graph=capture(lambda:step(mark))
    for index in range(count):
        ready={tag.split()[2] for tag,_ in marks if int(tag.split()[1])==index}
        if required-ready:
            raise ValueError(("outputs without marks",index,required-ready))
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    for trial in range(12):
        values=[]
        for i in range(8):
            dist.barrier()
            a,b=(torch.cuda.Event(enable_timing=True) for _ in range(2))
            a.record()
            graph.replay()
            b.record()
            b.synchronize()
            endpoints={}
            for tag,event in marks:
                side,index,_=tag.split()
                key=side+index
                endpoints[key]=max(endpoints.get(key,0),a.elapsed_time(event))
            values.append((a.elapsed_time(b),endpoints))
        all_ranks=[None]*dist.get_world_size()
        dist.all_gather_object(all_ranks,values)
        if dist.get_rank()==0:
            print("ready_ms",trial,json.dumps(all_ranks),flush=True)
        if symm.check_err(): raise ValueError("component synchronization")
    # One separate replay for auditing the compiled collectives. No trace
    # activity is included in either the timer or the ready-event samples.
    with torch.profiler.profile() as profile:
        dist.barrier()
        graph.replay()
        torch.cuda.synchronize()
    if not dist.get_rank():
        profile.export_chrome_trace("replay.json")
    if symm.check_err():
        raise ValueError("profile synchronization")
    graph.reset()
