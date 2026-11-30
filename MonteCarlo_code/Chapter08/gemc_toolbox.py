"""Didactic core for the toolboxes of Chapter 8.

The functions expose logarithmic ratios, analyses, and small tests. They are not
a production engine: the potential and the boundary conditions are supplied from
outside so that each example keeps a single responsibility.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
from statistics import fmean, stdev
from typing import Iterable, Sequence


@dataclass(frozen=True)
class TwoBoxState:
    """Minimal state of the composite system."""

    n1: int
    n2: int
    v1: float
    v2: float

    def validate(self, n_total: int, v_total: float, *, atol: float = 1e-12) -> None:
        if self.n1 < 0 or self.n2 < 0:
            raise ValueError("Occupations cannot be negative")
        if self.v1 <= 0.0 or self.v2 <= 0.0:
            raise ValueError("Volumes must be positive")
        if self.n1 + self.n2 != n_total:
            raise ValueError("N1 + N2 = N was violated")
        if not math.isclose(self.v1 + self.v2, v_total, abs_tol=atol, rel_tol=0.0):
            raise ValueError("V1 + V2 = V was violated")


def accept_log_ratio(log_ratio: float, rng: random.Random) -> bool:
    """Metropolis in logarithms; avoids computing exp(log_ratio) when it is large."""

    if log_ratio >= 0.0:
        return True
    return math.log(rng.random()) < log_ratio


def logsumexp(values: Iterable[float]) -> float:
    values = list(values)
    if not values:
        raise ValueError("At least one value is needed")
    pivot = max(values)
    if pivot == -math.inf:
        return -math.inf
    return pivot + math.log(math.fsum(math.exp(x - pivot) for x in values))


def logmeanexp(values: Iterable[float]) -> float:
    values = list(values)
    return logsumexp(values) - math.log(len(values))


def widom_mu_excess(delta_u_test: Sequence[float], beta: float) -> float:
    """Returns beta*mu_ex through a numerically stable exponential average."""

    return -logmeanexp(-beta * du for du in delta_u_test)


def transfer_log_ratio(
    *,
    beta: float,
    delta_u: float,
    n_source: int,
    n_destination: int,
    v_source: float,
    v_destination: float,
    log_q_reverse_over_forward: float = 0.0,
) -> float:
    """Logarithm of the acceptance ratio for a transfer source -> destination."""

    if n_source <= 0:
        return -math.inf
    return (
        -beta * delta_u
        + math.log(n_source)
        - math.log(v_source)
        + math.log(v_destination)
        - math.log(n_destination + 1)
        + log_q_reverse_over_forward
    )


def volume_log_ratio_linear(
    *,
    beta: float,
    delta_u: float,
    n1: int,
    n2: int,
    old_v1: float,
    old_v2: float,
    new_v1: float,
    new_v2: float,
) -> float:
    """Symmetric proposal in V1; the exponents are N1 and N2."""

    return (
        -beta * delta_u
        + n1 * math.log(new_v1 / old_v1)
        + n2 * math.log(new_v2 / old_v2)
    )


def volume_log_ratio_logit(
    *,
    beta: float,
    delta_u: float,
    n1: int,
    n2: int,
    old_v1: float,
    old_v2: float,
    new_v1: float,
    new_v2: float,
) -> float:
    """Symmetric proposal in x=log(V1/V2); includes the Jacobian."""

    return (
        -beta * delta_u
        + (n1 + 1) * math.log(new_v1 / old_v1)
        + (n2 + 1) * math.log(new_v2 / old_v2)
    )


def volumes_from_logit(x: float, v_total: float) -> tuple[float, float]:
    """Stable transformation from x=log(V1/V2) to positive volumes."""

    if x >= 0.0:
        e = math.exp(-x)
        v1 = v_total / (1.0 + e)
    else:
        e = math.exp(x)
        v1 = v_total * e / (1.0 + e)
    # Keeps both volumes inside the open domain even when exp(x)
    # or the subtraction lose resolution at the floating-point extremes.
    if v1 <= 0.0:
        v1 = math.nextafter(0.0, v_total)
    elif v1 >= v_total:
        v1 = math.nextafter(v_total, 0.0)
    return v1, v_total - v1


def label_vapor_liquid(n1: int, v1: float, n2: int, v2: float) -> tuple[float, float]:
    """Labels each observation by density, not by a fixed box identity."""

    rho1, rho2 = n1 / v1, n2 / v2
    return min(rho1, rho2), max(rho1, rho2)


def block_statistics(values: Sequence[float], block_size: int) -> tuple[float, float, int]:
    """Mean and standard error of the means of complete blocks."""

    if block_size < 1:
        raise ValueError("block_size must be positive")
    n_blocks = len(values) // block_size
    if n_blocks < 2:
        raise ValueError("At least two complete blocks are needed")
    means = [
        fmean(values[i * block_size : (i + 1) * block_size])
        for i in range(n_blocks)
    ]
    return fmean(means), stdev(means) / math.sqrt(n_blocks), n_blocks


def select_log_weights(log_weights: Sequence[float], rng: random.Random) -> tuple[int, float]:
    """Selects a CBMC trial and returns its index and log(Rosenbluth weight)."""

    log_w = logsumexp(log_weights)
    probabilities = [math.exp(x - log_w) for x in log_weights]
    threshold = rng.random()
    cumulative = 0.0
    for index, probability in enumerate(probabilities):
        cumulative += probability
        if threshold <= cumulative:
            return index, log_w
    return len(probabilities) - 1, log_w


def cbmc_transfer_log_ratio(
    *,
    n_source: int,
    n_destination: int,
    v_source: float,
    v_destination: float,
    log_w_new: float,
    log_w_old: float,
    beta_delta_u_rest: float = 0.0,
) -> float:
    """CBMC transfer; delta_u_rest excludes what is already contained in W."""

    if n_source <= 0:
        return -math.inf
    return (
        math.log(n_source * v_destination)
        - math.log((n_destination + 1) * v_source)
        + log_w_new
        - log_w_old
        - beta_delta_u_rest
    )


def replica_exchange_log_ratio(beta_i: float, energy_i: float, beta_j: float, energy_j: float) -> float:
    """Ratio for exchanging configurations between two temperatures."""

    return (beta_i - beta_j) * (energy_i - energy_j)


def cfcmc_lambda_log_ratio(
    *,
    beta: float,
    energy_old: float,
    energy_new: float,
    bias_old: float,
    bias_new: float,
    log_proposal_reverse_over_forward: float = 0.0,
) -> float:
    """Logarithmic ratio for a change of lambda in CFCMC.

    The convention is pi_biased proportional to exp(-beta U + eta).
    The proposal term allows asymmetric moves without hiding their
    Metropolis-Hastings correction.
    """

    return (
        -beta * (energy_new - energy_old)
        + (bias_new - bias_old)
        + log_proposal_reverse_over_forward
    )


def reweighted_mean(
    observable: Sequence[float],
    energies: Sequence[float],
    beta_old: float,
    beta_new: float,
) -> float:
    """Local reweighting of an observable between nearby temperatures."""

    if len(observable) != len(energies) or not observable:
        raise ValueError("Observable and energies must have the same nonzero length")
    log_weights = [-(beta_new - beta_old) * u for u in energies]
    norm = logsumexp(log_weights)
    return math.fsum(a * math.exp(w - norm) for a, w in zip(observable, log_weights))


def write_manifest(path: str | Path, *, state: TwoBoxState, settings: dict) -> None:
    """Saves the state and enough decisions to audit a run."""

    payload = {"state": asdict(state), "settings": settings}
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
