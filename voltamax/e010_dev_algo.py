from textwrap import dedent


def _source(text):
    return dedent(text).strip('\n') + '\n'


def _case(slug, issue, files, fix, public, hidden):
    return {
        'id': f'e010-dev-{slug}',
        'issue': dedent(issue).strip(),
        'files': {'repo/__init__.py': '', **{f'repo/{name}': _source(text) for name, text in files.items()}},
        'fix': {f'repo/{name}': _source(text) for name, text in fix.items()},
        'public': _source(public),
        'hidden': _source(hidden),
    }


TASKS = [
    _case(
        'coordinate-trace',
        """
        The coordinate import pipeline shortcuts overlapping rules and loses ranges when
        it chains conversions. Repair both public functions.

        In rules.py, compile_rules(rules) takes an iterable of integer triples (lo, hi,
        delta), with lo <= hi. A rule adds delta to the input coordinate x if lo <= x < hi.
        The *first* matching row in input order wins, even when its delta is zero. Use the
        original input to the stage when choosing the row: do not apply a second row to
        its output. Uncovered coordinates map to themselves. Return a list of (lo, hi,
        delta) triples describing the same mapping, sorted by lo and disjoint, with no
        empty or zero-delta triples. Touching triples with equal delta must coalesce.
        Compilation should take O(r log(r + 1)) time and O(r) space for r input rows.

        In trace.py, trace(stages, start, stop) takes an iterable of stages (each stage is
        itself an iterable of rules as above) and integer start <= stop. Return a list of
        (lo, hi, total_delta) triples covering [start, stop) in ORIGINAL coordinate order.
        For any original x in one of these triples, its final value after all stages is
        x + total_delta. Include identity pieces, merge touching pieces with equal total
        delta, and return [] for an empty domain. Two different original positions may
        land at the same coordinate; both positions still belong in the result.

        Accept one-pass iterables, do not mutate inputs, and support negative coordinates
        and arbitrarily wide ranges. Do not iterate over individual coordinates or scan
        a whole compiled table for each incoming piece. After compiling a stage of s
        triples, applying it to p incoming pieces should take O(p log(s + 2) + k) time,
        where k counts all pieces emitted by splitting against that table (before merging).
        """,
        {
            'rules.py': """
                def compile_rules(rules):
                    return sorted((lo, hi, delta) for lo, hi, delta in rules if lo < hi and delta)
            """,
            'trace.py': """
                from .rules import compile_rules


                def trace(stages, start, stop):
                    pieces = [(start, stop, 0)]
                    for rules in stages:
                        table = compile_rules(rules)
                        pieces = [(lo, hi, delta + next(
                            (shift for a, b, shift in table if a <= lo + delta < b), 0
                        )) for lo, hi, delta in pieces]
                    return pieces
            """,
        },
        {
            'rules.py': """
                from heapq import heappop, heappush


                def _append(pieces, lo, hi, delta):
                    if pieces and pieces[-1][1] == lo and pieces[-1][2] == delta:
                        pieces[-1] = pieces[-1][0], hi, delta
                    else:
                        pieces.append((lo, hi, delta))


                def compile_rules(rules):
                    rows = sorted((lo, index, hi, delta)
                                  for index, (lo, hi, delta) in enumerate(rules) if lo < hi)
                    pieces, active = [], []
                    i = 0
                    x = rows[0][0] if rows else 0
                    while i < len(rows) or active:
                        while i < len(rows) and rows[i][0] == x:
                            _, priority, hi, delta = rows[i]
                            heappush(active, (priority, hi, delta))
                            i += 1
                        # Only the winner can change the mapping at an end boundary.
                        while active and active[0][1] <= x:
                            heappop(active)
                        if not active:
                            if i == len(rows):
                                break
                            x = rows[i][0]
                            continue
                        _, end, delta = active[0]
                        if i < len(rows):
                            end = min(end, rows[i][0])
                        if delta:
                            _append(pieces, x, end, delta)
                        x = end
                    return pieces
            """,
            'trace.py': """
                from bisect import bisect_right
                from operator import itemgetter

                from .rules import _append, compile_rules

                _end = itemgetter(1)


                def trace(stages, start, stop):
                    if start == stop:
                        return []
                    pieces = [(start, stop, 0)]
                    for rules in stages:
                        table = compile_rules(rules)
                        if not table:
                            continue
                        updated = []
                        for lo, hi, delta in pieces:
                            x, stop_image = lo + delta, hi + delta
                            i = bisect_right(table, x, key=_end)
                            while i < len(table):
                                a, b, shift = table[i]
                                if a >= stop_image:
                                    break
                                if x < a:
                                    _append(updated, x - delta, a - delta, delta)
                                    x = a
                                end = min(b, stop_image)
                                _append(updated, x - delta, end - delta, delta + shift)
                                x = end
                                if x == stop_image:
                                    break
                                i += 1
                            if x < stop_image:
                                _append(updated, x - delta, hi, delta)
                        pieces = updated
                    return pieces
            """,
        },
        """
        from repo.rules import compile_rules
        from repo.trace import trace

        assert compile_rules(iter([(2, 6, 8), (0, 4, 3), (6, 9, 8)])) == [
            (0, 2, 3), (2, 9, 8),
        ]
        assert trace(iter([iter([(0, 4, 10)]), iter([(12, 14, -10)])]), 0, 6) == [
            (0, 2, 10), (2, 6, 0),
        ]
        """,
        """
        from random import Random

        from repo.rules import compile_rules
        from repo.trace import trace


        class OnePass:
            def __init__(self, rows):
                self.rows = rows
                self.used = False

            def __iter__(self):
                if self.used:
                    raise AssertionError('input iterated twice')
                self.used = True
                return iter(self.rows)


        masked = [(1, 3, 0), (0, 4, 7), (4, 4, 99)]
        assert compile_rules(OnePass(masked)) == [(0, 1, 7), (3, 4, 7)], 'identity wins by priority'
        assert trace(OnePass([OnePass(masked)]), 0, 4) == [(0, 1, 7), (1, 3, 0), (3, 4, 7)]
        assert trace([], 12, 12) == []
        assert trace([], -4, 1) == [(-4, 1, 0)]
        assert trace([[(0, 2, 4)], [(4, 6, 3), (7, 9, 100)]], 0, 6) == [
            (0, 2, 7), (2, 4, 0), (4, 6, 3),
        ], 'colliding images retain both source spans and move only once in a stage'


        def point(rows, x):
            for lo, hi, shift in rows:
                if lo <= x < hi:
                    return x + shift
            return x


        def runs(shifts, start):
            if not shifts:
                return []
            bounds = [0] + [i for i in range(1, len(shifts)) if shifts[i] != shifts[i - 1]]
            return [(start + a, start + b, shifts[a]) for a, b in zip(bounds, bounds[1:] + [len(shifts)])]


        rng = Random(34580)
        for trial in range(240):
            chain = []
            for _ in range(rng.randrange(7)):
                rows = []
                for _ in range(rng.randrange(18)):
                    lo = rng.randint(-30, 30)
                    rows.append((lo, lo + rng.randrange(18), rng.randint(-15, 15)))
                chain.append(rows)
                expected = runs([point(rows, x) - x for x in range(-30, 48)], -30)
                assert compile_rules(OnePass(rows)) == [piece for piece in expected if piece[2]], trial
            start = rng.randint(-30, 30)
            stop = start + rng.randrange(40)
            values = list(range(start, stop))
            for stage in chain:
                values = [point(stage, x) for x in values]
            expected = runs([value - x for x, value in enumerate(values, start)], start)
            before = [stage[:] for stage in chain]
            assert trace(OnePass([OnePass(stage) for stage in chain]), start, stop) == expected, trial
            assert chain == before, 'input rules were changed'

        big = 10 ** 40
        assert trace([[(0, big, big)], [(big, 2 * big, -big)]], -big, 2 * big) == [
            (-big, big, 0), (big, 2 * big, -big),
        ]
        # Many distinct pieces, but each touches at most one row in the next stage.
        n = 28000
        forward = ((4 * i, 4 * i + 1, 1) for i in range(n))
        backward = ((4 * i + 1, 4 * i + 2, -1) for i in reversed(range(n)))
        merged = [(0, 1, 0)] + [
            piece for i in range(n) for piece in
            ((4 * i + 1, 4 * i + 2, -1), (4 * i + 2, min(4 * i + 5, 4 * n), 0))
        ]
        assert trace([forward, backward], 0, 4 * n) == merged
        """,
    ),
    _case(
        'link-history',
        """
        The circuit history viewer mishandles repeated cable insertions and reports stale
        connectivity after cables are unplugged. Repair cable.py and timeline.py.

        Every event is a triple (kind, u, v), where kind is 'add', 'remove', or 'query'.
        Endpoints are integers, and the cable between u and v is undirected. 'add' adds
        one copy of a cable; 'remove' removes one copy if any exist, or does nothing if
        none exist. A cable is present exactly when it has a positive copy count. Loops
        and repeated events are legal. A query does not alter any copy count.

        cable.lifetimes(events) accepts a one-pass iterable and returns a list of
        (begin, end, u, v) tuples in any order, with u <= v. Each record is a maximal
        half-open interval of event indices where the cable is present: begin is the
        index of the add from zero copies; end is the index of the removal to zero, or
        the number of events if it is never removed to zero. Query events count toward
        indices. This API must take O(m) expected time for m events.

        timeline.answers(size, events) accepts the number of vertices (a nonnegative
        integer) and a one-pass iterable of events whose endpoints are in [0, size).
        Return a list of booleans for queries in chronological order. A query is true
        when its endpoints are in the same connected component using currently present
        cables; a vertex is always connected to itself. Start with no cables. Do not
        mutate inputs. The event history is available offline: for m events and n
        vertices, take O(n + m log(m + 2) log(n + 2)) expected time and
        O(n + m log(m + 2)) space, not a graph search per query.
        """,
        {
            'cable.py': """
                def lifetimes(events):
                    begin = {}
                    spans = []
                    end = 0
                    for end, (kind, u, v) in enumerate(events, 1):
                        edge = tuple(sorted((u, v)))
                        if kind == 'add':
                            begin[edge] = end - 1
                        elif kind == 'remove' and edge in begin:
                            spans.append((begin.pop(edge), end - 1, *edge))
                    spans.extend((start, end, *edge) for edge, start in begin.items())
                    return spans
            """,
            'timeline.py': """
                from .cable import lifetimes


                def answers(size, events):
                    events = list(events)
                    parent = list(range(size))

                    def root(u):
                        while parent[u] != u:
                            u = parent[u]
                        return u

                    for _, _, u, v in lifetimes(events):
                        parent[root(u)] = root(v)
                    return [root(u) == root(v) for kind, u, v in events if kind == 'query']
            """,
        },
        {
            'cable.py': """
                def lifetimes(events):
                    active = {}
                    spans = []
                    end = 0
                    for end, (kind, u, v) in enumerate(events, 1):
                        if kind == 'query':
                            continue
                        edge = (u, v) if u <= v else (v, u)
                        record = active.get(edge)
                        if kind == 'add':
                            start, copies = record if record is not None else (end - 1, 0)
                            active[edge] = start, copies + 1
                        elif record is not None:
                            start, copies = record
                            if copies == 1:
                                del active[edge]
                                spans.append((start, end - 1, *edge))
                            else:
                                active[edge] = start, copies - 1
                    spans.extend((start, end, *edge) for edge, (start, _) in active.items())
                    return spans
            """,
            'timeline.py': """
                from .cable import lifetimes


                def answers(size, events):
                    events = list(events)
                    if not events:
                        return []
                    base = 1 << (len(events) - 1).bit_length()
                    buckets = [None] * (2 * base)
                    for start, end, u, v in lifetimes(events):
                        # Cover the lifetime by maximal disjoint event-tree nodes.
                        lo, hi = base + start, base + end
                        edge = u, v
                        while lo < hi:
                            if lo & 1:
                                if buckets[lo] is None:
                                    buckets[lo] = []
                                buckets[lo].append(edge)
                                lo += 1
                            if hi & 1:
                                hi -= 1
                                if buckets[hi] is None:
                                    buckets[hi] = []
                                buckets[hi].append(edge)
                            lo //= 2
                            hi //= 2

                    parent = list(range(size))
                    weights = [1] * size
                    changes = []
                    result = []

                    def root(u):
                        # Do not compress paths: a union must be reversible in constant time.
                        while parent[u] != u:
                            u = parent[u]
                        return u

                    def visit(node):
                        checkpoint = len(changes)
                        for u, v in buckets[node] or ():
                            u, v = root(u), root(v)
                            if u == v:
                                continue
                            if weights[u] < weights[v]:
                                u, v = v, u
                            changes.append((u, v))
                            parent[v] = u
                            weights[u] += weights[v]
                        if node < base:
                            visit(2 * node)
                            visit(2 * node + 1)
                        elif node - base < len(events):
                            kind, u, v = events[node - base]
                            if kind == 'query':
                                result.append(root(u) == root(v))
                        while len(changes) > checkpoint:
                            u, v = changes.pop()
                            weights[u] -= weights[v]
                            parent[v] = v

                    visit(1)
                    return result
            """,
        },
        """
        from repo.cable import lifetimes
        from repo.timeline import answers

        events = [('add', 1, 0), ('add', 1, 2), ('query', 0, 2),
                  ('remove', 2, 1), ('query', 0, 2), ('query', 1, 1)]
        assert sorted(lifetimes(iter(events))) == [(0, 6, 0, 1), (1, 3, 1, 2)]
        assert answers(3, iter(events)) == [True, False, True]
        """,
        """
        from collections import Counter
        from random import Random

        from repo.cable import lifetimes
        from repo.timeline import answers


        class OnePass:
            def __init__(self, rows):
                self.rows = rows
                self.used = False

            def __iter__(self):
                if self.used:
                    raise AssertionError('input iterated twice')
                self.used = True
                return iter(self.rows)


        many = [('remove', 0, 1), ('add', 1, 0), ('add', 0, 1), ('remove', 0, 1),
                ('query', 0, 1), ('remove', 1, 0), ('query', 0, 1), ('add', 1, 1)]
        assert sorted(lifetimes(OnePass(many))) == [(1, 5, 0, 1), (7, 8, 1, 1)], 'copy count defines lifetime'
        result = answers(2, OnePass(many))
        assert isinstance(result, list) and result[0] is True and result[1] is False and len(result) == 2
        assert answers(0, OnePass([])) == []
        assert lifetimes(OnePass([])) == []


        def oracle(events):
            counts = Counter()
            snapshots, results = [], []
            for kind, u, v in events:
                edge = tuple(sorted((u, v)))
                if kind == 'add':
                    counts[edge] += 1
                elif kind == 'remove':
                    counts[edge] = max(0, counts[edge] - 1)
                present = {edge for edge, count in counts.items() if count}
                snapshots.append(present)
                if kind == 'query':
                    reached = {u}
                    while True:
                        more = {b for a, b in present if a in reached} | {a for a, b in present if b in reached}
                        if more <= reached:
                            break
                        reached.update(more)
                    results.append(v in reached)
            spans = []
            for u, v in counts:
                # Run boundaries derived from a per-slot membership vector, not event transitions.
                pattern = [False] + [(u, v) in active for active in snapshots] + [False]
                bounds = [i for i, (a, b) in enumerate(zip(pattern, pattern[1:])) if a != b]
                spans.extend((a, b, u, v) for a, b in zip(bounds[::2], bounds[1::2]))
            return sorted(spans), results


        rng = Random(91274)
        for trial in range(320):
            size = rng.randrange(1, 10)
            events = [(rng.choice(('add', 'remove', 'query', 'query')), rng.randrange(size), rng.randrange(size))
                      for _ in range(rng.randrange(90))]
            before = events[:]
            spans, expected = oracle(events)
            assert sorted(lifetimes(OnePass(events))) == spans, trial
            assert answers(size, OnePass(events)) == expected, trial
            assert events == before, 'event input was changed'

        # A long chain alternately cut and reconnected at many different positions.
        n, rounds = 32000, 18000

        def workload():
            for u in range(n - 1):
                yield 'add', u, u + 1
            for i in range(rounds):
                u = n // 4 + (i * 7919) % (n // 2)
                yield 'remove', u + 1, u
                yield 'query', 0, n - 1
                yield 'add', u, u + 1
                yield 'query', 0, n - 1

        assert answers(n, workload()) == [False, True] * rounds
        """,
    ),
]
