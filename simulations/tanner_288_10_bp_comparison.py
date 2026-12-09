"""
Fault complex of the [[288, 10]] quantum Tanner code, decoded with BP and BP+OSD, directly and via the
homotopy to the Tanner code.

One round of simulations: BATCH_RUNS shots per (method, probability), printed to the terminal.
usage: python tanner_288_10_bp_comparison.py [batch_runs]
"""
import sys

import numpy as np

from homotopydecoding.simulation import simulate_decoding
from homotopydecoding.homotopy.codehomotopy import qcTOq
from homotopydecoding.code.codes import Code
from homotopydecoding.code.quantumcode import QTannerCode
from homotopydecoding.code.classiccode import RepetitionCode
from homotopydecoding.decoder.algorithms import BP, BPOSD
from homotopydecoding.decoder.homotopydecoder import Homotopy

N, K = 288, 10
METHODS = ["bp", "bposd", "homotopy_bp", "homotopy_bposd"]
PROBABILITIES = np.logspace(np.log10(5e-4), np.log10(1e-2), 10)
BATCH_RUNS = int(sys.argv[1]) if len(sys.argv) > 1 else 10_000

BP_ARGS = dict(max_iter=1_000, ms_scaling_factor=0, schedule="serial", bp_method="minimum_sum")
OSD_ARGS = dict(osd_method="osd_cs", osd_order=10)


def build(method, probability):
    tanner = QTannerCode(n=N, k=K)
    distance = int(tanner.d)
    tannerT = Code.from_complex(tanner.complex.dual(), distance)
    repT = Code.from_complex(RepetitionCode(distance).complex.dual(), distance)
    fttannerT = Code.from_complex(tannerT.complex.otimes(repT.complex), distance)
    homSec = qcTOq(tannerT, repT)

    if method == "bp":
        decoder = BP(fttannerT.H, probability, **BP_ARGS)
    elif method == "bposd":
        decoder = BPOSD(fttannerT.H, probability, **BP_ARGS, **OSD_ARGS)
    elif method == "homotopy_bp":
        decoder = Homotopy(homSec, 1, BP(tannerT.H, distance * probability, **BP_ARGS))
    else:
        decoder = Homotopy(homSec, 1, BPOSD(tannerT.H, distance * probability, **BP_ARGS, **OSD_ARGS))
    return fttannerT, decoder, distance


if __name__ == "__main__":
    for method in METHODS:
        for probability in PROBABILITIES:
            code, decoder, distance = build(method, probability)
            _, _, _, invalids, failures = simulate_decoding(distance, probability, BATCH_RUNS, code, decoder, None)
            print(f"{method}, p = {probability:.4g}: failures {failures}/{BATCH_RUNS}, invalids {invalids}", flush=True)
