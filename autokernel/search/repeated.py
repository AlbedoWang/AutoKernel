"""Typed, port-preserving equivalence on the original forward graph."""
from __future__ import annotations

import json
from collections import defaultdict
from copy import copy
from dataclasses import replace
from functools import cached_property

from autokernel.kernel.expr import (Binary, Cast, Concat, Const, Mask, Reduce, Restrict, Tensor, Unary,
                                    replace as replace_expr, struct_key, walk)
from autokernel.mesh import candidates as C
from autokernel.mesh.egraph import value_sources
from autokernel.mesh.partial import _prefix_statistics
from autokernel.mesh.placement import Place
from autokernel.price.frag import _priced
from autokernel.search.export import rename_tensors


def _name(value, names):
    if isinstance(value, str):
        return names.get(value, value)
    if isinstance(value, (tuple, list)):
        return [_name(item, names) for item in value]
    if isinstance(value, dict):
        return {_name(key, names): _name(item, names) for key, item in value.items()}
    return value


def _packed(*items):
    return json.dumps(items, sort_keys=True, separators=(",", ":"), default=str)


def _canonical(e, names, memo):
    """a key of expression e, equal for expressions that differ only in the order of the terms of a product or a sum
    (mul, add: commutative and associative) and in the names `names` maps: two ops computing the same function key
    alike whichever order their terms were built in"""
    if e.id in memo:
        return memo[e.id]
    if isinstance(e, Tensor):
        k = ("T", names.get(e.name, e.name), e.axes)
    elif isinstance(e, Binary) and e.op in ("mul", "add"):
        terms, stack = [], [e]
        while stack:
            x = stack.pop()
            if isinstance(x, Binary) and x.op == e.op:
                stack += [x.a, x.b]
            else:
                terms.append(_canonical(x, names, memo))
        k = ("B", e.op, tuple(sorted(terms, key=repr)))
    elif isinstance(e, Binary):
        k = ("B", e.op, _canonical(e.a, names, memo), _canonical(e.b, names, memo))
    elif isinstance(e, Const):
        k = ("C", repr(e.value))
    elif isinstance(e, Unary):
        k = ("U", e.fn, _canonical(e.x, names, memo))
    elif isinstance(e, Cast):
        k = ("CAST", e.src_dtype, e.dst_dtype, _canonical(e.x, names, memo))
    elif isinstance(e, Mask):
        k = ("M", e.row_axis, e.col_axis, e.row_map, e.col_map, e.window, _canonical(e.x, names, memo))
    elif isinstance(e, Concat):
        k = ("CAT", e.axis, tuple((a, _canonical(x, names, memo)) for a, x in e.parts))
    elif isinstance(e, Restrict):
        k = ("AT", e.axis, e.part, e.offset, _canonical(e.x, names, memo))
    else:
        assert isinstance(e, Reduce), type(e)
        k = ("R", e.op, e.axis, _canonical(e.x, names, memo))
    memo[e.id] = k
    return k


def _bind(mapping, reverse, source, target):
    if mapping.get(source, target) != target or reverse.get(target, source) != source:
        return False
    mapping[source], reverse[target] = target, source
    return True


class RepeatedGraph:
    """Match upstream through identical input ports, leaving the graph and its edges intact."""

    def __init__(self, g, seq, fixed, output, tiling_filter, resident_filter=None):
        self.g, self.fixed, self.output, self.filter = g, fixed, output, tiling_filter
        self.resident = {w: C.resident_layouts(g, w) for w in g.params}
        if resident_filter is not None:
            self.resident = {w: [lay for lay in lays if resident_filter(w, lay)] or lays
                             for w, lays in self.resident.items()}
        self.pos = {op: i for i, op in enumerate(seq)}
        self.users = defaultdict(list)
        self.companions = {}
        for op in g.ops:
            for i, t in enumerate(op.inputs):
                self.users[t].append((op.name, i))
            stats = tuple(op.stats) or _prefix_statistics(g, op)     # (as mesh/partial.coupled_stat reads them)
            if len(stats) == 1:
                stat, = stats
                self.companions.update({t: stat for t in op.outputs if t != stat})
        self.ports = {op.name: tuple(self._with_companions((*op.inputs, *op.outputs))) for op in g.ops}
        self.tensor_keys = {t: self._tensor_key(t) for t in g.tensors}
        self.op_keys = {}
        for op in g.ops:
            names = {t: f"port{i}" for i, t in enumerate(self.ports[op.name])}
            # an optimizer's state (mesh/semantics: <weight>:master, :m, :v, :step) is named after its weight's port
            reads = {**names, **{n.name: f"{names[w]}:{s}" for n in walk(op.roots.values())
                                 if isinstance(n, Tensor) and ":" in n.name
                                 for w, s in [n.name.rsplit(":", 1)] if w in names}}
            # (the iteration space is a set, and an expression is keyed up to the order of commutative terms: an
            # e-graph node keeps the term order of the first of its equal expressions to be built)
            memo = {}
            self.op_keys[op.name] = _packed(
                op.kind, op.phase, sorted(op.iter_axes), sorted(op.contract_axes),
                tuple(names[t] for t in op.inputs), tuple(names[t] for t in op.outputs),
                _name(op.linear_in, names), self._companion_pairs(names),
                [(names[t], self.tensor_keys[t]) for t in names],
                _name({k: v for k, v in op.spec.items() if k != "expr"}, names), _name(tuple(op.stats), names),
                [_canonical(r, reads, memo) for r in op.roots.values()],
            )
        self.roles, self.region_maps = self._regions(seq)
        self._tiles, self._tile_specs = {}, {}
        self._tensor_roles = self._input_roles()

    def _with_companions(self, tensors):
        # A hook may read an attention statistic that is absent from the logical input list.
        tensors = tuple(tensors)
        return dict.fromkeys((*tensors, *(self.companions[t] for t in tensors if t in self.companions)))

    def _companion_pairs(self, slots):
        return tuple((i, slots[self.companions[t]]) for t, i in slots.items() if t in self.companions)

    def _definition_key(self, t):
        """A derived resident's definition up to the names of the values it reads (each read by its position of first
        appearance, its axes and dtype): the residents of isomorphic layers have equal keys."""
        g = self.g
        root = g.definitions[t]
        reads = list(dict.fromkeys(n.name for n in walk([root]) if isinstance(n, Tensor)))
        local = {name: f"read{i}" for i, name in enumerate(reads)}
        renamed = replace_expr(root, {n.id: Tensor(local[n.name], n.axes) for n in walk([root]) if isinstance(n, Tensor)})
        return struct_key(renamed), tuple((g.tensors[name].axes, g.tensors[name].dtype) for name in reads)

    def _tensor_key(self, t):
        g = self.g
        value = g.tensors[t]
        param = g.params.get(t)
        # A recompute alias retains its source identity.  A derived resident is keyed by its definition's structure,
        # an extracted class by its number of alternative sources (the sources themselves are ports of the matched
        # producers), so the classes and residents of isomorphic layers match.
        alias = getattr(g, "recompute_aliases", {}).get(t)
        sources = tuple(value_sources(g, t))
        if alias is not None:
            opaque = t
        elif t in g.definitions:
            opaque = ("definition", self._definition_key(t))
        elif sources != (t,):
            opaque = ("sources", len(sources))
        else:
            opaque = None
        return (value.axes, value.dtype, value.role, t in g.inputs, t in g.outputs, t in getattr(g, "step_inputs", ()),
                str(self.fixed.get(t, "")), str(self.output.get(t, "")), opaque, tuple(map(str, self.resident.get(t, ()))),
                None if param is None else (str(param.resident), param.flat, param.master_dtype, param.opt_states,
                                            param.bucket))

    def _writers(self, t):
        """the ops writing value t, in order: its producer; an e-graph class's: the producer of each of its sources
        (empty when a source has none -- an input, a parameter)"""
        g = self.g
        sources = value_sources(g, t)
        producers = tuple(g.producer(s) for s in sources)
        return producers if all(producers) else ()

    def _grow(self, seeds, roles):
        """the instances of the group seeded by `seeds` (ops of one key) and their port bindings: the seeds, then in
        lock step the writers of each input port (through an e-graph class, the writer of each of its sources) while
        the instances' ops share a key, are unclaimed (`roles`, this group) and bind port by port"""
        g = self.g
        maps, revs = [{} for _ in seeds], [{} for _ in seeds]
        claimed, instances, pending, seedset = set(), [], [seeds], set(seeds)
        while pending:
            peers = pending.pop()
            if len(set(peers)) != len(peers) or any(n in roles or n in claimed for n in peers):
                continue
            if instances and seedset.intersection(peers):
                continue
            if len({self.op_keys[n] for n in peers}) != 1:
                continue
            added, ok = [], True
            for m, r, n in zip(maps, revs, peers):
                for a, b in zip(self.ports[peers[0]], self.ports[n]):
                    if m.get(a, b) != b or r.get(b, a) != a:
                        ok = False
                        break
                    if a not in m:
                        m[a], r[b] = b, a
                        added.append((m, r, a, b))
                if not ok:
                    break
            if not ok:
                for m, r, a, b in added:
                    del m[a], r[b]
                continue
            claimed.update(peers)
            instances.append(peers)
            for ports in zip(*(g.op_by_name(n).inputs for n in peers)):
                writers = [self._writers(t) for t in ports]
                if not writers[0] or len({len(w) for w in writers}) != 1:
                    continue
                for k, producers in enumerate(zip(*writers)):
                    written = [value_sources(g, t)[k] for t in ports]
                    if len({op.outputs.index(t) for op, t in zip(producers, written)}) == 1:
                        pending.append(tuple(op.name for op in producers))
        return instances, maps

    def _regions(self, seq):
        """isomorphic regions of the graph (cf. autoparallel's get_identical_regions): ops bucketed by their key alone
        (not by their writers: the first of repeated layers reads the model's head, the others the layer before);
        each bucket of at least two unclaimed ops grows a group (_grow), and the group covering the most ops is taken
        first (among equal ones the latest in the order), its ops claimed, until no bucket grows one.  Taking the
        largest first is what keeps two branches of one instance (two residual adds of a layer, its q and k paths)
        from being paired as instances: a layer-wide group claims them before their own buckets are taken."""
        buckets = defaultdict(list)
        for name in seq:
            buckets[self.op_keys[name]].append(name)
        roles, maps, trials = {}, [], {}
        while True:
            best = None
            for key, names in buckets.items():
                seeds = tuple(n for n in names if n not in roles)
                if len(seeds) < 2:
                    continue
                trial = trials.get(key)
                if trial is None or trial[0] != seeds or any(n in roles for peers in trial[1] for n in peers):
                    trial = trials[key] = (seeds, *self._grow(seeds, roles))
                if trial[1]:
                    rank = (sum(map(len, trial[1])), self.pos[seeds[0]])
                    if best is None or rank > best[0]:
                        best = rank, key
            if best is None:
                break
            _, instances, bindings = trials.pop(best[1])
            for peers in instances:
                for idx, n in enumerate(peers):
                    roles[n] = peers[0], idx
            maps.append(tuple(dict(binding, **dict(zip((row[0] for row in instances), nodes)))
                              for binding, nodes in zip(bindings, zip(*instances))))
        for n in seq:
            roles.setdefault(n, (n, 0))
        return roles, maps

    def _input_roles(self):
        roles = {}
        for t, occurrences in self.users.items():
            if self.g.producer(t) is not None or not occurrences:
                continue
            # the representative roles of its readers and the ports they read it at: the inputs of isomorphic
            # occurrences match (an input every occurrence reads has one role of its own, all its readers listed --
            # the occurrence indices of different regions need not agree)
            nodes = [self.roles[n] for n, _ in occurrences]
            roles[t] = tuple(sorted((role, i) for (role, _), (_, i) in zip(nodes, occurrences)))
        return roles

    def tensor_role(self, t):
        prod = self.g.producer(t)
        if prod is not None:
            return self.roles[prod.name][0], prod.outputs.index(t)
        sources = tuple(value_sources(self.g, t))
        if sources != (t,) and all(self.g.producer(s) is not None for s in sources):
            # an e-graph class: the roles of the producers of its sources (isomorphic layers' classes match)
            return ("class", tuple(sorted(self.tensor_role(s) for s in sources)))
        return self._tensor_roles.get(t, t)

    def resident_class(self, t, layouts):
        return self.tensor_role(t), self.tensor_keys[t], tuple(layout.per_unit for layout in layouts)

    def binding(self, source, target):
        """Map each real op and tensor in the representative occurrence bijectively."""
        a, b = {}, {}
        for start, end in zip(source, target):
            if (self.op_keys[start] != self.op_keys[end] or not _bind(a, b, start, end)
                    or not all(_bind(a, b, x, y) for x, y in zip(self.ports[start], self.ports[end]))):
                return None
        return a

    def tilings(self, name, serial=False, filtered=True):
        op = self.g.op_by_name(name)
        key = name, serial, filtered
        if key not in self._tiles:
            rep = self.roles[name][0]
            base = rep, serial
            if base not in self._tile_specs:
                self._tile_specs[base] = C.tilings(self.g, self.g.op_by_name(rep), serial=serial)
            raw = self._tile_specs[base]
            if rep != name:
                names = self.binding((rep,), (name,))
                raw = [replace(t, op=name, accept_partial=tuple((u, names[p]) for u, p in t.accept_partial)) for t in raw]
            self._tiles[key] = tuple(t for t in raw if not filtered or self.filter is None or self.filter(op, t))
        return self._tiles[key]

    def window_key(self, ops, ins=(), outs=(), serial=False):
        """Port identity, surrounding graph roles and concrete admissible single-op tilings."""
        tensors = dict.fromkeys(t for n in ops for t in self.ports[n])
        slots = {t: i for i, t in enumerate(tensors)}
        nodes = {n: i for i, n in enumerate(ops)}
        ports = []
        for t in tensors:
            p = self.g.producer(t)
            source = ("internal", nodes[p.name]) if p is not None and p.name in nodes else ("edge", self.tensor_role(t))
            users = [(("internal", nodes[n]) if n in nodes else ("edge", self.roles[n][0]), i)
                     for n, i in self.users[t]]
            ports.append((self.tensor_keys[t], source, tuple(sorted(users))))
        return (
            tuple((self.roles[n][0], self.pos[n] - self.pos[ops[0]]) for n in ops),
            tuple(tuple(slots[t] for t in self.ports[n]) for n in ops), self._companion_pairs(slots),
            tuple(ports), tuple(slots[t] for t in ins), tuple(slots[t] for t in outs),
            tuple(tuple((t.map, t.mesh_serial, tuple((u, slots[p]) for u, p in t.accept_partial))
                        for t in self.tilings(n, serial)) for n in ops),
        )

    def windows(self, windows, sources):
        groups = {}
        for w in windows:
            key = (self.window_key(w.ops, w.inputs, w.exported),
                   tuple(tuple(str(lay) for lay in sources(t)) for t in self._with_companions(w.inputs)))
            group = groups.setdefault(key, [])
            names = self.binding(group[0][0].ops, w.ops) if group else {}
            if names is None:
                groups[None, w.ops] = [(w, {})]
            else:
                group.append((w, names))
        return groups.values()


def _move_frag(frag, place, delta):
    buffers = tuple(replace(b, live=("seg", *(s + delta for s in b.live[1:])))
                    if b.live[0] == "seg" else b for b in frag.buffers)
    return replace(frag, place=place, buffers=buffers)


def _op_place(frag, segment):
    delta = segment - frag.place.seg
    place = Place(segment, tuple(s + delta for s in frag.place.issue), tuple(s + delta for s in frag.place.live))
    return _move_frag(frag, place, delta)


def _ledger_fragment(frag, names):
    """Project the real ports and buffer declarations. Executable bodies stay on the representative."""
    args = dict(frag.body.args)
    fields = tuple((k, args[k]) for k in ("allocations", "shared", "input_storage") if k in args)
    body = replace(frag.body, args=fields, contract=())
    view = rename_tensors(replace(frag, body=body, steps=None), names)
    if "views" in args:                     # rank-local geometry carries no tensor names
        view = replace(view, body=replace(view.body, args=(*view.body.args, ("views", args["views"]))))
    return replace(view, steps=frag.steps)


class CandidateOccurrence:
    """A representative candidate and its real graph binding for the planner's ledger."""

    def __init__(self, template, names, seg):
        self.template, self.names, self.seg = template, names, seg
        self.time = template.time

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "template"), name)

    @cached_property
    def _ports(self):
        c = self.template
        return rename_tensors((c.op, c.tiling, c.ins, c.outs, c.out_bytes, c.modes, c.cover_tilings), self.names)

    op = property(lambda self: self._ports[0])
    tiling = property(lambda self: self._ports[1])
    ins = property(lambda self: self._ports[2])
    outs = property(lambda self: self._ports[3])
    out_bytes = property(lambda self: self._ports[4])
    modes = property(lambda self: self._ports[5])
    cover_tilings = property(lambda self: self._ports[6])
    # inputs a warm variant (search/prefetch.py) reads from L2, in this occurrence's names
    prefetched = property(lambda self: tuple(self.names.get(t, t) for t in getattr(self.template, "prefetched", ())))

    @cached_property
    def window(self):
        return tuple(self.names.get(op, op) for op in self.template.window)

    @cached_property
    def edges(self):
        # A template may already have cached the digest in its own tensor names.
        return rename_tensors(tuple(replace(edge) for edge in self.template.edges), self.names)

    @cached_property
    def frag(self):
        f = self.template.frag
        if f is None:
            return None
        # (a serial program: the whole fragment in this occurrence's names -- its plan names the tensors it fetches,
        # its body how it moves them)
        view = rename_tensors(f, self.names) if f.steps is not None else _ledger_fragment(f, self.names)
        return _op_place(view, self.seg)

    def in_key(self, t):
        return str(self.ins[t]) + (f"|{self.modes[t]}" if t in self.modes else "")

    def materialize(self):
        from autokernel.search.export import _renamed

        c = copy(self.template)
        excluded = ("frag", "kernel", "edges")
        c.__dict__.update(rename_tensors({k: v for k, v in vars(c).items() if k not in excluded}, self.names))
        c.seg, c.time, c.edges = self.seg, self.time, self.edges
        if "penalized" in vars(self):
            c.penalized = self.penalized
        if c.frag is not None:
            c.frag = _priced(_op_place(rename_tensors(c.frag, self.names), c.seg), c.time, c.link)
        if getattr(c, "kernel", None) is not None:
            c.kernel = copy(_renamed(c.kernel))
            c.kernel.rename = self.names
        return c


class TransferOccurrence:
    """A relative placement and port binding over a representative transfer."""

    def __init__(self, template, need, delta, names=None):
        """names: the template's tensor and its value sources (a resident, an e-graph class's producers) -> this
        occurrence's (default: the transferred tensor only)"""
        self.template, self._need, self.delta = template, need, delta
        self._source_names = names

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "template"), name)

    @property
    def tensor(self):
        return self._need[0]

    def need_key(self):
        return self._need

    @property
    def _names(self):
        return self._source_names or {self.template.tensor: self.tensor}

    def _segment(self, s):
        return s if s < 0 else s + self.delta

    @cached_property
    def place(self):
        place = self.template.place
        return Place(self.c_first, tuple(map(self._segment, place.issue)), tuple(map(self._segment, place.live)))

    @property
    def c_first(self):
        return self._segment(self.template.c_first)

    @property
    def c_last(self):
        return self._segment(self.template.c_last)

    @property
    def p_seg(self):
        return self._segment(self.template.p_seg)

    @property
    def _source_read_end(self):
        return self.c_last if self.real.kind.startswith("fused") else self.place._copy_read_end

    def source_segment(self, i):
        return self._segment(self.template.source_segment(i))

    @cached_property
    def sources(self):
        return tuple(replace(lay, tensor=self._names.get(lay.tensor, lay.tensor)) for lay in self.template.sources)

    @cached_property
    def src(self):
        lay = self.template.src
        return replace(lay, tensor=self._names.get(lay.tensor, lay.tensor))

    @cached_property
    def dst(self):
        return replace(self.template.dst, tensor=self.tensor)

    @cached_property
    def transfer(self):
        return replace(self.template.transfer, tensor=self.tensor, src=self.src, dst=self.dst)

    def _place_frag(self, frag):
        return replace(_move_frag(frag, self.place, self.delta),
                       key=(*frag.key[:-3], self.p_seg, self.c_first, self.c_last))

    @cached_property
    def frag(self):
        f = self.template.frag
        return None if f is None else self._place_frag(_ledger_fragment(f, self._names))

    def materialize(self):
        f = self.template.frag
        if f is not None:
            f = _priced(self._place_frag(rename_tensors(f, self._names)), self.time)
        return replace(self.template, transfer=self.transfer, p_seg=self.p_seg, c_last=self.c_last,
                       place=self.place, frag=f, nk=self._need[2] if self.template.nk else "")
