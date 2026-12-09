"""
Toric code (x) dual repetition code, both of size d, decoded with MWPM on the toric code: scan.

One round of simulations: BATCH_RUNS shots per (distance, probability), printed to the terminal.
usage: python toric_repetition_to_toric_scan.py [batch_runs]
"""
import sys

import numpy as np

from homotopydecoding.simulation import simulate_decoding
from homotopydecoding.homotopy.codehomotopy import fttcTOtc
from homotopydecoding.code.codes import Code
from homotopydecoding.decoder.algorithms import MWPM
from homotopydecoding.decoder.homotopydecoder import Homotopy

DISTANCES = [7, 9, 17, 19]
PROBABILITIES = np.logspace(np.log10(5e-4), np.log10(1e-2), 10)
BATCH_RUNS = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000


def build(distance, probability):
    homSec = fttcTOtc(distance, distance)
    fttc = Code.from_complex(homSec.section.source, distance)
    tc = Code.from_complex(homSec.section.target, distance)

    decoder = Homotopy(homSec, 1, MWPM(tc.H, probability))
    return fttc, decoder


if __name__ == "__main__":
    for distance in DISTANCES:
        for probability in PROBABILITIES:
            code, decoder = build(distance, probability)
            _, _, _, invalids, failures = simulate_decoding(distance, probability, BATCH_RUNS, code, decoder, None)
            print(f"d = {distance}, p = {probability:.4g}: failures {failures}/{BATCH_RUNS}, invalids {invalids}", flush=True)
