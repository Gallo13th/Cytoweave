"""Numerical conditional sampler for the existing fixed-depth panel law.

Run with the remote analysis environment (Numba). No data access.
"""
import math

import numpy as np
from numba import njit, prange


@njit(cache=True)
def proposal(eta, delta, depth):
    # h = exp(eta)*r; E[K_i] = h_i * exp(delta_i) / Z_i.
    base = np.exp(eta - np.max(eta))
    tilt = np.exp(delta)
    r = depth / base.sum()
    zero = np.empty_like(base)
    lam = np.empty_like(base)
    for _ in range(64):
        total = var = 0.
        for i in range(len(base)):
            a = r * base[i]
            lam[i] = a
            z = math.exp(-a) - tilt[i] * math.expm1(-a)
            zero[i] = math.exp(-a) / z
            m = a * tilt[i] / z
            total += m
            var += m * (1 + a - m)
        if abs(total - depth) <= 1e-9 * depth:
            break
        if var <= 0 or not math.isfinite(var):
            raise ArithmeticError("invalid tilted variance")
        r *= math.exp(max(-2.,min(2.,(depth - total)/var)))
    else:
        raise ArithmeticError("no tilted radius")
    # Any pivot is valid. Prefer a broad variable with a small point mass.
    pivot = np.argmax(np.minimum(lam, 1 / (2*np.pi*(zero + 1e-100)**2)))
    return lam, zero, pivot


@njit(cache=True)
def draw(lam, zero, depth, pivot, limit, out):
    a = lam[pivot]
    loga = math.log(a)
    lp0 = math.log(zero[pivot]) if zero[pivot] > 0 else -math.inf
    norm = math.log1p(-zero[pivot]) - a - math.log(-math.expm1(-a))
    mode = max(1, int(math.floor(a)))
    ceiling = max(lp0, norm + mode * loga - math.lgamma(mode + 1.))
    for attempt in range(1,limit + 1):
        total = 0
        for i in range(len(lam)):
            if i == pivot:
                continue
            u = np.random.random()
            x = 0
            if u >= zero[i]:
                rate = lam[i]
                if rate < 4:
                    v = (u - zero[i]) / (1 - zero[i])
                    term = rate / math.expm1(rate)
                    cdf = term
                    x = 1
                    while cdf < v:
                        x += 1
                        term *= rate / x
                        if cdf + term == cdf:
                            return -2
                        cdf += term
                else:
                    for _ in range(1000):
                        x = np.random.poisson(rate)
                        if x:
                            break
                    if x == 0:
                        return -3
            out[i] = x
            total += x
        k = depth - total
        if k < 0:
            continue
        lp = lp0 if k == 0 else norm + k*loga - math.lgamma(k + 1.)
        if lp >= ceiling or np.random.random() < math.exp(lp - ceiling):
            out[pivot] = k
            return attempt
    return -1


@njit(cache=True, parallel=True)
def _generate(eta, delta, depth, n, seed, limit):
    lam, zero, pivot = proposal(eta, delta, depth)
    x = np.zeros((n,len(eta)),np.int32)
    attempts = np.empty(n,np.int64)
    for i in prange(n):
        np.random.seed((seed + i) % 4294967296)
        attempts[i] = draw(lam,zero,depth,pivot,limit,x[i])
    return x, attempts


def generate(params, depth, n, seed, limit=100000):
    a = np.asarray(params, dtype=np.float64)
    if a.ndim!=2 or a.shape[0]!=2 or not a.shape[1] or not np.isfinite(a).all():
        raise ValueError("expected two finite parameter rows")
    if not all(type(i) is int and i>0 for i in [depth,n,limit]) or depth>1_000_000:
        raise ValueError("invalid positive budget")
    x, attempts = _generate(a[0],a[1],depth,n,seed,limit)
    if attempts.min()<=0 or x.min()<0 or not (x.sum(axis=1)==depth).all():
        raise ArithmeticError(f"conditional draw failed: {attempts.min()}")
    return x, attempts


@njit(cache=True, parallel=True)
def step(theta, first, second, proportions, discovery, depths, offsets, iteration, seed, rate, limit):
    # Stratum probabilities are n_i / n. Adam rescales each arm's coordinates.
    size, _, genes = theta.shape
    attempts = np.empty(size,np.int64)
    for i in prange(size):
        np.random.seed((seed + iteration*size + i) % 4294967296)
        n = offsets[i+1] - offsets[i]
        depth = depths[np.random.randint(offsets[i],offsets[i+1])]
        lam, zero, pivot = proposal(theta[i,0], theta[i,1], depth)
        y = np.empty(genes,np.int32)
        attempts[i] = draw(lam, zero, depth, pivot, limit, y)
        if attempts[i] <= 0:
            continue
        for j in range(2):
            for g in range(genes):
                if j == 0:
                    diff = y[g] - depth * proportions[i,g]
                else:
                    diff = (1. if y[g] > 0 else 0.) - discovery[i,g]
                grad = diff * n / offsets[-1]
                first[i,j,g] = .9*first[i,j,g] + .1*grad
                second[i,j,g] = .999*second[i,j,g] + .001*grad*grad
                theta[i,j,g] -= rate * first[i,j,g] / (math.sqrt(second[i,j,g]) + 1e-12)
        theta[i,0] -= theta[i,0].mean()
    return attempts
