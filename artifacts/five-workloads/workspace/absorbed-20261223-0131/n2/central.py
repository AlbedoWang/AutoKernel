"""Separate replay of the existing output-ready marks in Stack.stack."""
import json
import torch
import torch.distributed as dist
from proto.ir_study.h100_anchor.execute import capture

def record(ex,symm):
    marks=[]
    def mark(tag):
        ev=torch.cuda.Event(enable_timing=True,external=True)
        ev.record()
        marks.append((tag,ev))
    graph=capture(lambda:ex.stack(mark))
    required={"X1","dX0",*ex.case.paired}
    for index in range(4):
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
        all_ranks=[None]*2
        dist.all_gather_object(all_ranks,values)
        if dist.get_rank()==0:
            print("ready_ms",trial,json.dumps(all_ranks),flush=True)
        if symm.check_err(): raise ValueError("component synchronization")
