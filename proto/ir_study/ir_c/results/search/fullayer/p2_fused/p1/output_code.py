"""P1 rule 3 check: Inductor's generated code (TORCH_LOGS=output_code, one rank's stderr) per compiled fused function --
its arguments (assert_size_stride), the Triton kernels it launches in call(), extern / aten calls (not comments),
intermediate buffers (empty_strided), the .to(tl.bfloat16) roundings in its kernels, and the kernels whose only work is
a copy (a separate write-back kernel: the name has "copy" and no other aten op).  Prints one line per compiled module
and the full call() of the modules whose argument shapes match SHOW (a regex).
usage: python output_code.py RANK_STDERR.log [SHOW_REGEX]"""
import re
import sys

PREFIX = re.compile(r"^.*?\[__output_code\] ?")


def modules(text):
    """the generated modules: the lines between "Output code: " and "Output code written to" (log prefix removed)"""
    out, cur = [], None
    for line in text.splitlines():
        if "[__output_code]" not in line:
            continue
        body = PREFIX.sub("", line, count=1)
        if body.startswith("Output code written to"):
            if cur is not None:
                out.append("\n".join(cur))
            cur = None
        elif body.startswith("Output code:"):
            cur = []
        elif cur is not None:
            cur.append(body)
    return out


def kernel(m, name):
    """the source of Triton kernel `name` in module m"""
    i = m.find(f"{name} = async_compile.triton(")
    return m[i:m.find("''', device_str", i)]


def main(path, show=None):
    mods = modules(open(path, errors="replace").read())
    print(f"{path}: {len(mods)} compiled modules")
    for k, m in enumerate(mods):
        i = m.find("def call(")
        call = m[i:] if i >= 0 else ""
        j = call.find("\n    def ", 1) if call.startswith("def call(self") else call.find("\ndef ", 1)
        call = call[:j] if j > 0 else call
        code = "\n".join(line for line in call.splitlines() if not line.strip().startswith("#"))
        grouped = re.search(r"assert_size_stride_grouped\(\(([^)]*)\), (\(.*?\)\)), ", code)
        if grouped:
            ins = [(a.strip(), sh, "") for a, sh in zip(grouped.group(1).split(","), re.findall(r"\([^()]*\)",
                                                                                               grouped.group(2)))]
        else:
            ins = re.findall(r"assert_size_stride\((arg\d+_1), (\([^)]*\)), (\([^)]*\))", code)
        launches = re.findall(r"(triton_\w+)\.run\(", code)
        extern = re.findall(r"(extern_kernels\.\w+|aten\.\w+|torch\.ops\.\w+\.\w+)", code)
        bufs = re.findall(r"(buf\d+) = empty_strided_cuda\(([^)]*\))", code)
        copy_only = [n for n in launches if re.fullmatch(r"triton_\w+_fused_copy_?\d*", n)]
        roundings = sum(kernel(m, n).count(".to(tl.bfloat16)") for n in dict.fromkeys(launches))
        print(f"  module {k}: args {[(a, s) for a, s, _ in ins]}; launches {len(launches)} {launches}; "
              f"extern/aten {extern}; intermediate buffers {len(bufs)} {[b for b, _ in bufs]}; "
              f"copy-only kernels {copy_only}; .to(tl.bfloat16) in its kernels {roundings}")
        if show and re.search(show, str([s for _, s, _ in ins])):
            print("    ---- call():")
            print("\n".join("    " + line for line in call.splitlines()))
            for name in dict.fromkeys(launches):
                body = kernel(m, name)
                stores = re.findall(r"tl\.store\(([^,]+),", body)
                loads = re.findall(r"tl\.load\(([^,]+),", body)
                sig = re.search(r"def triton_\w+\(([^)]*)\)", body)
                print(f"    ---- {name}: signature ({sig.group(1) if sig else '?'}); loads {loads}; stores {stores}")


if __name__ == "__main__":
    main(*sys.argv[1:])
