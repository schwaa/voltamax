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
        'patch-panel',
        """
        The recording studio's software patch panel can leave live routes changed after a failed edit.
        Repair PatchPanel in panel.py and its edits.py helper without changing the public API.

        PatchPanel() starts with no routes at revision 0. snapshot() returns (revision, routes),
        where routes is an immutable tuple of (output, source) pairs sorted by output. A previously
        returned snapshot must never change. An output maps to at most one source, and a committed
        source may feed at most one output. Names are nonempty strings, compared exactly as given.

        apply(revision, edits) attempts a batch and returns the resulting revision. revision must
        be a nonnegative int (not bool); raise ValueError for other values. If it isn't the current
        revision, return None without pulling anything from edits. Otherwise process edits in order,
        accepting a one-pass iterable of tuples (output, before, after) of length three. before and
        after are source names or None, where None means disconnected. Raise ValueError for a malformed
        edit. For each well-formed edit, the output must currently have the route described by before,
        including changes already staged by this batch. If it doesn't, return None immediately without
        pulling more edits. Otherwise stage the route described by after. Source uniqueness is checked
        only after the iterable is exhausted: a temporary duplicate is allowed (including during
        swaps), but a duplicate in the final routing returns None.

        All failures, including exceptions from the input iterator (which propagate), leave the entire
        panel and its revision unchanged. Even snapshot() called by the iterable during apply must see
        only the committed state. No concurrent or re-entrant apply calls need be supported. A valid
        batch whose final routing is unchanged returns the existing revision, even if it staged changes
        along the way. Otherwise publish the whole batch and increment the revision exactly once.
        Processing a batch must take expected O(k) time and O(k) extra space for k edits regardless of
        unrelated existing routes. snapshot() can sort and materialize all routes.
        """,
        {
            'edits.py': """
                def checked_edits(edits):
                    for output, before, after in edits:
                        if not output:
                            raise ValueError('empty output')
                        yield output, before or None, after or None
            """,
            'panel.py': """
                from .edits import checked_edits


                class PatchPanel:
                    def __init__(self):
                        self._revision = 0
                        self._outputs = {}

                    def snapshot(self):
                        return self._revision, tuple(self._outputs.items())

                    def apply(self, revision, edits):
                        if revision != self._revision:
                            return None
                        for output, before, after in checked_edits(edits):
                            if self._outputs.get(output) != before:
                                return None
                            if after is None:
                                self._outputs.pop(output, None)
                            elif after in self._outputs.values():
                                return None
                            else:
                                self._outputs[output] = after
                        self._revision += 1
                        return self._revision
            """,
        },
        {
            'edits.py': """
                def _name(value):
                    return isinstance(value, str) and bool(value)


                def checked_edits(edits):
                    for edit in edits:
                        if not isinstance(edit, tuple) or len(edit) != 3:
                            raise ValueError('edit must be a triple')
                        output, before, after = edit
                        if (not _name(output) or (before is not None and not _name(before))
                                or (after is not None and not _name(after))):
                            raise ValueError('invalid routing name')
                        yield output, before, after
            """,
            'panel.py': """
                from .edits import checked_edits


                class PatchPanel:
                    def __init__(self):
                        self._revision = 0
                        self._outputs = {}
                        self._sources = {}

                    def snapshot(self):
                        return self._revision, tuple(sorted(self._outputs.items()))

                    def apply(self, revision, edits):
                        if type(revision) is not int or revision < 0:
                            raise ValueError('invalid revision')
                        if revision != self._revision:
                            return None
                        pending = {}
                        for output, before, after in checked_edits(edits):
                            current = pending[output] if output in pending else self._outputs.get(output)
                            if current != before:
                                return None
                            pending[output] = after

                        changes = {out: src for out, src in pending.items()
                                   if self._outputs.get(out) != src}
                        claimed = set()
                        for source in changes.values():
                            if source is None:
                                continue
                            owner = self._sources.get(source)
                            if source in claimed or (owner is not None and owner not in changes):
                                return None
                            claimed.add(source)

                        if not changes:
                            return self._revision
                        for output in changes:
                            old = self._outputs.pop(output, None)
                            if old is not None:
                                del self._sources[old]
                        for output, source in changes.items():
                            if source is not None:
                                self._outputs[output] = source
                                self._sources[source] = output
                        self._revision += 1
                        return self._revision
            """,
        },
        """
        from repo.panel import PatchPanel

        panel = PatchPanel()
        initial = panel.snapshot()
        assert panel.apply(0, iter([('right', None, 'violin'), ('left', None, 'piano')])) == 1
        assert initial == (0, ())
        assert panel.snapshot() == (1, (('left', 'piano'), ('right', 'violin')))

        before = panel.snapshot()
        assert panel.apply(1, [('left', 'piano', 'bass'), ('right', 'drums', None)]) is None
        assert panel.snapshot() == before

        assert panel.apply(1, [('left', 'piano', 'violin'), ('right', 'violin', 'piano')]) == 2
        assert panel.snapshot() == (2, (('left', 'violin'), ('right', 'piano')))
        assert before == (1, (('left', 'piano'), ('right', 'violin')))

        assert panel.apply(2, [('center', None, 'violin')]) is None
        assert panel.apply(2, [('center', None, None)]) == 2
        assert panel.snapshot() == (2, (('left', 'violin'), ('right', 'piano')))
        """,
        """
        from random import Random
        from repo.panel import PatchPanel

        panel = PatchPanel()
        assert panel.apply(0, [('main', None, 'guitar')]) == 1
        before = panel.snapshot()
        assert panel.apply(1, [('main', 'guitar', None), ('main', None, 'guitar')]) == 1
        assert panel.apply(1, [('main', 'guitar', 'keys'), ('aux', None, 'keys'),
                               ('main', 'keys', None)]) == 2
        assert panel.snapshot() == (2, (('aux', 'keys'),))
        assert before == (1, (('main', 'guitar'),))

        def untouched():
            raise AssertionError('unexpected pull')
            yield

        assert panel.apply(1, untouched()) is None
        for revision in (-1, True, 2.0, '2'):
            try:
                panel.apply(revision, untouched())
            except ValueError:
                pass
            else:
                raise AssertionError(revision)

        before = panel.snapshot()
        def late_guard():
            yield ('aux', 'keys', 'guitar')
            assert panel.snapshot() == before
            yield ('aux', 'keys', None)
            raise AssertionError('guard failure must stop iteration')
        assert panel.apply(2, late_guard()) is None
        assert panel.snapshot() == before

        problem = RuntimeError('input interrupted')
        def broken_batch():
            yield ('aux', 'keys', None)
            assert panel.snapshot() == before
            raise problem
        try:
            panel.apply(2, broken_batch())
        except RuntimeError as error:
            assert error is problem
        else:
            raise AssertionError('iterator error swallowed')
        assert panel.snapshot() == before

        for invalid in (['new', None, 'guitar'], ('new', None), ('', None, 'guitar'),
                        ('new', '', None), ('new', None, ''), ('new', None, 1)):
            try:
                panel.apply(2, iter([('aux', 'keys', None), invalid]))
            except ValueError:
                pass
            else:
                raise AssertionError(invalid)
            assert panel.snapshot() == before
        assert panel.apply(2, [('aux', 'keys', None), ('front', None, 'keys'),
                               ('back', None, 'keys')]) is None
        assert panel.snapshot() == before
        assert panel.apply(2, [('aux', 'keys', None), ('back', None, 'keys')]) == 3

        rng = Random(817)
        panel, revision, model = PatchPanel(), 0, {}
        outputs = list('ABCDE')
        sources = [None, *'12345']
        for step in range(850):
            edited = model.copy()
            batch = []
            for _ in range(rng.randrange(7)):
                out = rng.choice(outputs)
                before = edited.get(out) if rng.randrange(5) else rng.choice(sources)
                after = rng.choice(sources)
                batch.append((out, before, after))
                if after is None:
                    edited.pop(out, None)
                else:
                    edited[out] = after
            editor_revision = revision + rng.choice([0, 0, 0, 1])
            saved = panel.snapshot()
            old_expected = (revision, tuple(sorted(model.items())))
            expected = None
            if editor_revision == revision:
                trial = model.copy()
                for out, before, after in batch:
                    if trial.get(out) != before:
                        break
                    if after is None:
                        trial.pop(out, None)
                    else:
                        trial[out] = after
                else:
                    if len(set(trial.values())) == len(trial):
                        revision += trial != model
                        model = trial
                        expected = revision
            assert panel.apply(editor_revision, iter(batch)) == expected, (step, batch)
            assert panel.snapshot() == (revision, tuple(sorted(model.items()))), step
            assert saved == old_expected
        """,
    ),
    _case(
        'proof-desk',
        """
        The editorial proof desk is handing out the same manuscript under two leases and allowing
        expired workers to alter newer claims. Repair ProofDesk in desk.py and its agenda.py helper.

        ProofDesk() starts empty at time 0. Except for snapshot(), every method takes `now`, a
        nonnegative integer tick that must not precede the desk's current time. `ttl` in claim and
        renew is a strictly positive integer. Numeric arguments are integers and keys are nonempty
        strings. A negative/backwards `now` or nonpositive `ttl` raises ValueError before changing
        anything, including the clock and leases. An otherwise valid call advances the desk clock
        to `now` and returns every lease with deadline <= now to the ready queue, even if the method
        ends up returning False or None. No real clock is used. The API after advancing is:

        * put(key, rank, now) returns False if the key is already ready or leased; otherwise registers
          it and returns True. Lower rank comes first; ties are FIFO by successful registration.
        * claim(now, ttl) chooses the first ready manuscript, or returns None if there is none.
          It returns (key, token, deadline) with deadline = now + ttl. Tokens are consecutive positive
          integers starting at 1, consumed only on successful claims and never reused.
        * renew(token, now, ttl) returns the new deadline (now + ttl), or None if the token is no
          longer active. A renewal may shorten or extend a lease and discards its old deadline.
        * finish(token, now, retry=False) returns False for an inactive token. For an active token,
          remove that lease and return True: if retry is true the manuscript returns to the queue,
          otherwise it is removed completely and the key can be registered anew.

        Expiration or retry keeps the original rank and tie position; a completed manuscript
        registered again gets a fresh tie position. snapshot() returns the immutable triple
        (time, ready_keys, leases), with ready_keys a tuple in claim order and leases a tuple of
        (key, token, deadline) sorted by key. Reading it must not advance time or reorder work.
        Methods other than snapshot() should avoid scanning unrelated manuscripts or deadlines;
        use logarithmic-time agenda updates, plus processing of due deadline entries.
        """,
        {
            'agenda.py': """
                from heapq import heappop, heappush


                class Agenda:
                    def __init__(self):
                        self.ready = []
                        self.deadlines = []

                    def push(self, item):
                        rank, position, key = item
                        heappush(self.ready, (rank, key, position))

                    def pop(self):
                        if self.ready:
                            rank, key, position = heappop(self.ready)
                            return rank, position, key

                    def ordered(self):
                        return tuple(key for _, key, _ in sorted(self.ready))

                    def schedule(self, deadline, token):
                        heappush(self.deadlines, (deadline, token))

                    def due(self, now):
                        while self.deadlines and self.deadlines[0][0] < now:
                            yield heappop(self.deadlines)
            """,
            'desk.py': """
                from .agenda import Agenda


                class ProofDesk:
                    def __init__(self):
                        self._time = 0
                        self._agenda = Agenda()
                        self._items = {}
                        self._leases = {}
                        self._position = 0
                        self._token = 0

                    def _advance(self, now):
                        if now < self._time:
                            raise ValueError('invalid time')
                        self._time = now
                        for _, token in self._agenda.due(now):
                            lease = self._leases.pop(token, None)
                            if lease is not None:
                                key, _ = lease
                                self._agenda.push(self._items[key])

                    def put(self, key, rank, now):
                        if key in self._items:
                            return False
                        self._advance(now)
                        item = rank, self._position, key
                        self._position += 1
                        self._items[key] = item
                        self._agenda.push(item)
                        return True

                    def claim(self, now, ttl):
                        self._advance(now)
                        if ttl <= 0:
                            raise ValueError('invalid ttl')
                        item = self._agenda.pop()
                        if item is None:
                            return None
                        key = item[2]
                        self._token += 1
                        deadline = now + ttl
                        self._leases[self._token] = key, deadline
                        self._agenda.schedule(deadline, self._token)
                        return key, self._token, deadline

                    def renew(self, token, now, ttl):
                        self._advance(now)
                        if ttl <= 0:
                            raise ValueError('invalid ttl')
                        if token not in self._leases:
                            return None
                        key, _ = self._leases[token]
                        deadline = now + ttl
                        self._leases[token] = key, deadline
                        self._agenda.schedule(deadline, token)
                        return deadline

                    def finish(self, token, now, retry=False):
                        self._advance(now)
                        lease = self._leases.pop(token, None)
                        if lease is None:
                            return False
                        key, _ = lease
                        if retry:
                            self._agenda.push(self._items[key])
                        else:
                            del self._items[key]
                        return True

                    def snapshot(self):
                        leases = tuple(sorted((key, token, deadline)
                                              for token, (key, deadline) in self._leases.items()))
                        return self._time, self._agenda.ordered(), leases
            """,
        },
        {
            'agenda.py': """
                from heapq import heappop, heappush


                class Agenda:
                    def __init__(self):
                        self.ready = []
                        self.deadlines = []

                    def push(self, item):
                        heappush(self.ready, item)

                    def pop(self):
                        return heappop(self.ready) if self.ready else None

                    def ordered(self):
                        return tuple(key for _, _, key in sorted(self.ready))

                    def schedule(self, deadline, token):
                        heappush(self.deadlines, (deadline, token))

                    def due(self, now):
                        while self.deadlines and self.deadlines[0][0] <= now:
                            yield heappop(self.deadlines)
            """,
            'desk.py': """
                from .agenda import Agenda


                class ProofDesk:
                    def __init__(self):
                        self._time = 0
                        self._agenda = Agenda()
                        self._items = {}
                        self._leases = {}
                        self._position = 0
                        self._token = 0

                    def _advance(self, now):
                        if now < self._time:
                            raise ValueError('invalid time')
                        self._time = now
                        for deadline, token in self._agenda.due(now):
                            lease = self._leases.get(token)
                            if lease is not None and lease[1] == deadline:
                                key, _ = self._leases.pop(token)
                                self._agenda.push(self._items[key])

                    def put(self, key, rank, now):
                        self._advance(now)
                        if key in self._items:
                            return False
                        item = rank, self._position, key
                        self._position += 1
                        self._items[key] = item
                        self._agenda.push(item)
                        return True

                    def claim(self, now, ttl):
                        if ttl <= 0:
                            raise ValueError('invalid ttl')
                        self._advance(now)
                        item = self._agenda.pop()
                        if item is None:
                            return None
                        key = item[2]
                        self._token += 1
                        deadline = now + ttl
                        self._leases[self._token] = key, deadline
                        self._agenda.schedule(deadline, self._token)
                        return key, self._token, deadline

                    def renew(self, token, now, ttl):
                        if ttl <= 0:
                            raise ValueError('invalid ttl')
                        self._advance(now)
                        if token not in self._leases:
                            return None
                        key, _ = self._leases[token]
                        deadline = now + ttl
                        self._leases[token] = key, deadline
                        self._agenda.schedule(deadline, token)
                        return deadline

                    def finish(self, token, now, retry=False):
                        self._advance(now)
                        lease = self._leases.pop(token, None)
                        if lease is None:
                            return False
                        key, _ = lease
                        if retry:
                            self._agenda.push(self._items[key])
                        else:
                            del self._items[key]
                        return True

                    def snapshot(self):
                        leases = tuple(sorted((key, token, deadline)
                                              for token, (key, deadline) in self._leases.items()))
                        return self._time, self._agenda.ordered(), leases
            """,
        },
        """
        from repo.desk import ProofDesk

        desk = ProofDesk()
        assert desk.claim(0, 2) is None
        assert desk.put('zephyr', 2, 0)
        assert desk.put('almanac', 2, 0)
        assert desk.put('cello', 1, 0)
        assert desk.snapshot() == (0, ('cello', 'zephyr', 'almanac'), ())
        assert desk.claim(0, 4) == ('cello', 1, 4)
        assert desk.claim(1, 6) == ('zephyr', 2, 7)
        assert not desk.put('cello', -5, 1)
        before = desk.snapshot()
        assert desk.finish(1, 4) is False
        assert desk.claim(4, 3) == ('cello', 3, 7)
        assert before == (1, ('almanac',), (('cello', 1, 4), ('zephyr', 2, 7)))

        assert desk.finish(2, 4, retry=True)
        assert desk.claim(4, 2) == ('zephyr', 4, 6)
        assert desk.renew(4, 5, 8) == 13
        assert desk.snapshot() == (5, ('almanac',), (('cello', 3, 7), ('zephyr', 4, 13)))
        """,
        """
        from random import Random
        from repo.desk import ProofDesk

        desk = ProofDesk()
        assert desk.put('zine', 4, 0)
        assert desk.put('atlas', 4, 0)
        assert desk.claim(0, 3) == ('zine', 1, 3)
        assert desk.renew(1, 1, 7) == 8
        assert desk.put('zine', -10, 3) is False
        assert desk.snapshot() == (3, ('atlas',), (('zine', 1, 8),))
        assert desk.renew(1, 4, 2) == 6
        saved = desk.snapshot()
        for call in (lambda: desk.claim(8, 0), lambda: desk.renew(1, 9, -1),
                     lambda: desk.finish(1, 3), lambda: desk.put('zine', -10, -1)):
            try:
                call()
            except ValueError:
                pass
            else:
                raise AssertionError('invalid arguments accepted')
            assert desk.snapshot() == saved
        assert desk.renew(1, 6, 8) is None
        assert desk.claim(6, 10) == ('zine', 2, 16)
        assert desk.finish(1, 8) is False
        assert desk.snapshot() == (8, ('atlas',), (('zine', 2, 16),))
        assert desk.finish(2, 9)
        assert desk.put('zine', 4, 9)
        assert desk.claim(9, 8) == ('atlas', 3, 17)
        assert desk.claim(9, 8) == ('zine', 4, 17)
        assert desk.claim(16, 8) is None
        assert desk.snapshot() == (16, (), (('atlas', 3, 17), ('zine', 4, 17)))
        assert desk.claim(17, 8) == ('atlas', 5, 25)
        assert desk.claim(17, 8) == ('zine', 6, 25)

        rng = Random(1049)
        desk, time, token = ProofDesk(), 0, 0
        # The model stores registration order in dict iteration order and has no deadline agenda.
        manuscripts = {}
        for step in range(1200):
            now = time + rng.choice((-1, 0, 0, 0, 1, 2, 5))
            ttl = rng.choice((-1, 0, 1, 3, 4, 8, 13))
            key = rng.choice('zyxwvu')
            rank = rng.randrange(-2, 3)
            issued = [lease[0] for _, lease in manuscripts.values() if lease is not None]
            handle = rng.choice([max(token - 1, 0), token, token + 1, *issued])
            retry = bool(rng.randrange(2))
            method, args = rng.choice([('put', (key, rank, now)), ('claim', (now, ttl)),
                                       ('renew', (handle, now, ttl)), ('finish', (handle, now, retry))])
            call = getattr(desk, method)
            if now < time or (method in ('claim', 'renew') and ttl <= 0):
                try:
                    call(*args)
                except ValueError:
                    pass
                else:
                    raise AssertionError((step, method, args))
            else:
                time = now
                for candidate, (priority, lease) in manuscripts.items():
                    if lease is not None and lease[1] <= time:
                        manuscripts[candidate] = priority, None
                if method == 'put':
                    expected = key not in manuscripts
                    if expected:
                        manuscripts[key] = rank, None
                elif method == 'claim':
                    queue = [k for k, (_, lease) in manuscripts.items() if lease is None]
                    expected = None
                    if queue:
                        best = min(queue, key=lambda k: manuscripts[k][0])
                        token += 1
                        deadline = now + ttl
                        manuscripts[best] = manuscripts[best][0], (token, deadline)
                        expected = best, token, deadline
                else:
                    owned = next((k for k, (_, lease) in manuscripts.items()
                                  if lease is not None and lease[0] == handle), None)
                    if method == 'renew':
                        expected = None if owned is None else now + ttl
                        if owned is not None:
                            manuscripts[owned] = manuscripts[owned][0], (handle, expected)
                    else:
                        expected = owned is not None
                        if expected and retry:
                            manuscripts[owned] = manuscripts[owned][0], None
                        elif expected:
                            del manuscripts[owned]
                assert call(*args) == expected, (step, method, args, expected)
            ready = tuple(sorted((k for k, (_, lease) in manuscripts.items() if lease is None),
                                 key=lambda k: manuscripts[k][0]))
            active = tuple(sorted((k, *lease) for k, (_, lease) in manuscripts.items() if lease))
            assert desk.snapshot() == (time, ready, active), (step, method, args)
        """,
    ),
]
