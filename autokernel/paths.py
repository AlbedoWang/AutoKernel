"""File locations.

  data/                    shipped with the package (read-only inputs of the cost model)
    machines/<m>.json      machine models (hw.Machine); <m> = <host>x<world>, e.g. h100x8
    arch/                  GPU architecture constants (sm90.json) and per-machine overlays (machine_<m>.json)
    tables/<host>/         measured library leaves: leaf_tables.jsonl (GEMM / RMSNorm sweeps), leaf_measured*.jsonl
                           (exact local ops), attn_table.jsonl (attention)
    subgroups/<m>.jsonl    NCCL collectives measured over mesh sub-groups
    calib/<host>.json      per-op calibration ratios of library leaves
    prices/<m>.jsonl       measured generated-kernel prices (PriceStore rows)
    traces/                recorded MoE routing
  plans/<m>/               solver outputs and the default price store of a machine (repository root, created on use)

$AK_MACHINE (default h200x2) selects the machine; $AK_PLANS_SUB selects a separate plan set (e.g. ablations) under the
machine's plan directory, sharing its price store."""
import json
import os

PKG = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(PKG)
DATA = os.path.join(PKG, "data")
MACHINE = os.environ.get("AK_MACHINE", "h200x2")


def host(machine):
    """'h100x8' -> 'h100'"""
    return machine.split("x")[0]


def machine_json(machine):
    return os.path.join(DATA, "machines", f"{machine}.json")


def table(host_name, kind):
    """a measured table of a host: kind in leaf_tables | leaf_measured | leaf_measured_libonly | attn_table"""
    return os.path.join(DATA, "tables", host_name, f"{kind}.jsonl")


def subgroup_table(machine):
    return os.path.join(DATA, "subgroups", f"{machine}.jsonl")


def calib(host_name):
    return os.path.join(DATA, "calib", f"{host_name}.json")


def arch_dir():
    return os.path.join(DATA, "arch")


def prices(machine):
    """the shipped price store of a machine (measured generated-kernel times)"""
    return os.path.join(DATA, "prices", f"{machine}.jsonl")


def trace(name):
    return os.path.join(DATA, "traces", name)


def world():
    """GPUs of the machine (the mesh size of its workloads)"""
    try:
        return int(json.load(open(machine_json(MACHINE))).get("world", 2))
    except OSError:
        return 2


BASE = os.path.join(ROOT, "plans", MACHINE)
PLANS = os.path.join(BASE, os.environ["AK_PLANS_SUB"]) if os.environ.get("AK_PLANS_SUB") else BASE
PRICES = os.path.join(BASE, "measured.jsonl")


def plans_dir():
    """the machine's plan directory (created)"""
    os.makedirs(BASE, exist_ok=True)
    return BASE


def machine_libs(machine=None):
    """kernel libraries installed with the runtime on a machine (data/machines/<m>.json "libs"); runtime/lib.dispatch picks
    a library leaf's implementation among them, the same way when pricing (CPU) and when executing (GPU)"""
    machine = machine or MACHINE
    try:
        with open(machine_json(machine)) as f:
            return tuple(json.load(f).get("libs", ("cublas", "cudnn", "triton")))
    except FileNotFoundError:
        return ("cublas", "cudnn", "triton")
