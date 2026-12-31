"""Finite-scenario whole-DAG optimization. Prices are not a timing guarantee."""
from dataclasses import dataclass
from fractions import Fraction

from ..chain_search import Infeasible
from ..contextual import compatible, optimize, preparation, price, weighted
from ..dag import DAG, Plan
from ..bridge import VerifiedPlan


def worst(costs, ideal):
    """Exact maximum relative regret. Selected cold scenarios have positive totals."""
    if not ideal or min(ideal) <= 0:
        raise ValueError("relative regret requires positive scenario minima")
    return max(Fraction(v-best, best) for v,best in zip(costs,ideal,strict=True))


def no_worse(x, y):
    if len(x) != len(y):
        raise ValueError("different scenario dimensions")
    return all(a <= b for a,b in zip(x,y))


def retain(front, item):
    """Only call on equal future states or completed plans. Earlier ties win."""
    if any(no_worse(p.costs,item.costs) for p in front):
        return False
    front[:] = [p for p in front if not no_worse(item.costs,p.costs)]
    front.append(item)
    return True


@dataclass(frozen=True)
class Settings:
    calls: int = 100
    reserve: int = 0
    key_cap: int | None = None
    limit: int = 1_000_000

    def __post_init__(self):
        for x,minimum in ((self.calls,1),(self.reserve,0),(self.limit,1)):
            if type(x) is not int or x < minimum:
                raise ValueError("invalid calls, reserve or transition limit")
        if self.key_cap is not None and (type(self.key_cap) is not int or self.key_cap < 0):
            raise ValueError("invalid key cap")


def contexts(scenarios, slots):
    """Align prices by actual configuration, rejecting a missing or different arm."""
    rows = [compatible(ps,slots) for ps in scenarios]
    if not rows:
        raise ValueError("empty scenario set")
    def signature(ps):
        return [(p["depth"],p["ring"],p["openfhe"],tuple(p["scales"])) for p in ps]
    if any(signature(ps) != signature(rows[0]) for ps in rows[1:]):
        raise ValueError("scenario configurations differ")
    return tuple(zip(*rows,strict=True))


@dataclass(frozen=True)
class Label:
    path: Plan
    costs: tuple


@dataclass(frozen=True)
class Option:
    dag: DAG
    path: Plan
    profiles: tuple
    settings: Settings
    costs: tuple

    @property
    def depth(self):
        return self.profiles[0]["depth"]

    def materialize(self, *, expected_source, budget=60_000_000):
        triple = self.dag.export(self.path)
        bound = VerifiedPlan.from_case(triple,expected_source=expected_source,budget=budget)
        c = self.settings
        actual = tuple(price(bound,p,c.calls,key_cap=c.key_cap,reserve=c.reserve).total_ns
                       for p in self.profiles)
        levels = bound.graph.depths()
        if (actual != self.costs or frozenset(bound.graph.counts().offsets) != self.path.offsets
                or tuple(levels[r] for r in (0,*bound.ends)) != self.path.levels):
            raise ValueError("scenario ledger disagrees with verified graph")
        return bound,triple


@dataclass(frozen=True)
class Portfolio:
    options: tuple
    ideal: tuple
    visits: int
    peak: int
    pruned: int

    def choose(self, objective="robust"):
        if objective=="robust":
            return min(self.options,key=lambda p:(worst(p.costs,self.ideal),sum(p.costs)))
        if objective=="mean":
            return min(self.options,key=lambda p:sum(p.costs))
        raise ValueError("unknown scenario objective")


def _models(src, group, widths, settings):
    from copy import copy
    dag = DAG(src,weighted(group[0],settings.calls,True),widths=widths,
              reserve=settings.reserve,key_cap=settings.key_cap,limit=settings.limit)
    # Reuse exactly the same stages, liveness and topology in all scenarios.
    models = [dag]
    for profile in group[1:]:
        other = copy(dag)
        prices = weighted(profile,settings.calls,True)
        other.prices = tuple(prices["prices"])
        other.mixed = prices["mixed"]
        models.append(other)
    return models


def _extend(models, parent, choice):
    first = models[0].extend(parent.path,choice)
    if first is None:
        return None
    values = [first.score]
    # Price changes affect the additive increment only. Every model starts
    # from the same representative path with the first component's score.
    for model,old in zip(models[1:],parent.costs[1:],strict=True):
        child = model.extend(parent.path,choice)
        if child is None or child.live != first.live or child.offsets != first.offsets:
            raise ValueError("inconsistent scenario transition")
        values.append(old+child.score-parent.path.score)
    return Label(first,tuple(values))


def _finish(models, profiles, label, settings):
    square = any(isinstance(op,str) and op=="square" for op,*_ in models[0].nodes)
    total = tuple(cost+preparation(p,label.path.offsets,square,0)
                  for cost,p in zip(label.costs,profiles,strict=True))
    return Option(models[0],label.path,profiles,settings,total)


def search(src, scenarios, *, widths, settings=Settings(), exhaustive=False):
    """Search a single shared deployment across prices. No approximate beam."""
    groups = contexts(scenarios,len(src["input"]))
    widths = tuple(widths)
    complete = []
    visits, peak, pruned = 0,1,0
    for group in groups:
        if group[0]["depth"] < settings.reserve:
            continue
        models = _models(src,group,widths,settings)
        dag = models[0]
        layer = [Label(dag.initial,(0,)*len(group))]
        for stage in dag.stages:
            fronts = {}
            for parent in layer:
                for c in stage:
                    visits += 1
                    if visits > settings.limit:
                        raise RuntimeError("scenario transition budget exhausted")
                    child = _extend(models,parent,c)
                    if child is None:
                        continue
                    key = child.path.live,child.path.offsets
                    bucket = fronts.setdefault(key,[])
                    if exhaustive:
                        bucket.append(child)
                    else:
                        size = len(bucket)
                        retain(bucket,child)
                        pruned += size+1-len(bucket)
            layer = [p for bucket in fronts.values() for p in bucket]
            peak = max(peak,len(layer))
        for p in layer:
            option = _finish(models,group,p,settings)
            if exhaustive:
                complete.append(option)
            else:
                size = len(complete)
                retain(complete,option)
                pruned += size+1-len(complete)
    if not complete:
        raise Infeasible("no feasible deployment across scenarios")
    ideal = tuple(min(column) for column in zip(*(o.costs for o in complete),strict=True))
    if min(ideal) <= 0:
        raise ValueError("nonpositive scenario minimum")
    return Portfolio(tuple(complete),ideal,visits,peak,pruned)


def point(src, scenarios, which, *, widths, settings=Settings()):
    """Run a genuine single-profile DP, then replay that fixed path to audit its costs."""
    widths = tuple(widths)
    winner = optimize(src,scenarios[which],calls=settings.calls,widths=widths,
                      reserve=settings.reserve,key_cap=settings.key_cap,limit=settings.limit)
    group = next(g for g in contexts(scenarios,len(src["input"]))
                 if g[0]["depth"]==winner.profile["depth"])
    models = _models(src,group,widths,settings)
    current = Label(models[0].initial,(0,)*len(group))
    for choice in winner.path.choices:
        current = _extend(models,current,choice)
        if current is None:
            raise ValueError("point choice not replayable")
    answer = _finish(models,group,current,settings)
    if answer.costs[which] != winner.score:
        raise ValueError("replayed point cost changed")
    return answer


def switch(incumbent, challenger, *, margin_percent=None):
    """Use strict improvement in every scenario, or a fixed latest-price threshold."""
    if len(incumbent) != len(challenger) or not incumbent:
        raise ValueError("missing or mismatched costs")
    if margin_percent is None:
        return all(x < y for x,y in zip(challenger,incumbent))
    if type(margin_percent) is not int or not 0 <= margin_percent < 100:
        raise ValueError("invalid percentage")
    return 100*challenger[-1] < (100-margin_percent)*incumbent[-1]


def decide(src, scenarios, *, widths, settings=Settings(), margin_percent=1):
    widths = tuple(widths)
    candidates = search(src,scenarios,widths=widths,settings=settings)
    initial = point(src,scenarios,0,widths=widths,settings=settings)
    latest = point(src,scenarios,-1,widths=widths,settings=settings)
    if (initial.costs[0],latest.costs[-1]) != (candidates.ideal[0],candidates.ideal[-1]):
        raise ValueError("frontier missed a point minimum")
    robust = candidates.choose()
    return candidates, dict(incumbent=initial,latest=latest,
        margin=latest if switch(initial.costs,latest.costs,margin_percent=margin_percent) else initial,
        mean=candidates.choose("mean"),robust=robust,
        # Scenario zero chose the incumbent. Strictly beating its optimum
        # in that same scenario would be impossible.
        guard=robust if len(scenarios)>1 and switch(initial.costs[1:],robust.costs[1:]) else initial)
