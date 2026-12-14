"""Causal latency feedback. A proof family cannot change inside an anchored job."""
import math
from schedule import choose


class Online:
    def __init__(self, profile, memory_mib, rounds, *, groups=False, alpha=.5, guard=.05, confirmations=1):
        if not 0 < alpha <= 1 or not 0 <= guard < 1:
            raise ValueError('invalid update or switch guard')
        if type(confirmations) != int or confirmations < 1:
            raise ValueError('invalid confirmation count')
        self.confirmations = confirmations
        self.challenger, self.streak = None, 0
        self.options = choose(profile, memory_mib, rounds, groups=groups)['feasible']
        if not self.options:
            raise ValueError('no admissible mode')
        self.remaining = rounds
        self.costs = {o['mode']:profile[o['mode']].copy() for o in self.options}
        self.alpha, self.guard = alpha, guard
        self.active = None
        self.pending = None
        self.limit = memory_mib*1024

    def select(self):
        if not self.remaining or self.pending is not None:
            raise ValueError('invalid decision order')
        if self.active is None:
            selected = self.options[0]['mode']
        else:
            choices = [m for m in self.costs if (m == 'flat') == (self.active == 'flat')
                       and self.costs[m]['reserve_kib'] <= self.limit]
            if not choices:
                raise ValueError('no remaining compatible mode')
            def forecast(m):
                p = self.costs[m]
                return self.remaining*p['latency'] + (0 if m==self.active else p['startup'])
            selected = min(choices,key=forecast)
            if self.active in choices and forecast(selected) >= (1-self.guard)*forecast(self.active):
                selected = self.active
            if self.active in choices and selected != self.active:
                self.streak = self.streak+1 if self.challenger==selected else 1
                self.challenger = selected
                if self.streak < self.confirmations:
                    selected = self.active
            else:
                self.challenger, self.streak = None, 0
        self.pending = selected
        return selected

    def observe(self, seconds, peak_kib, load=0):
        if self.pending is None or not all(math.isfinite(x) for x in (seconds,peak_kib,load)) or (
                seconds<=0 or peak_kib<=0 or load<0):
            raise ValueError('invalid observation')
        p = self.costs[self.pending]
        p['latency'] += self.alpha*(seconds-p['latency'])
        if load:
            p['startup'] += self.alpha*(load-p['startup'])
        p['reserve_kib'] = max(p['reserve_kib'], (110*peak_kib+99)//100)
        self.remaining -= 1
        self.active, self.pending = self.pending, None
