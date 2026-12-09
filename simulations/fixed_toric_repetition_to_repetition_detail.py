"""
Toric code of fixed size (x) repetition code of size d, decoded with MWPM on the repetition code:
linear scan of the region where a threshold would be.

One round of simulations: BATCH_RUNS shots per (distance, probability), printed to the terminal.
usage: python fixed_toric_repetition_to_repetition_detail.py [batch_runs]
"""
import sys

import numpy as np

from homotopydecoding.simulation import simulate_decoding
from homotopydecoding.homotopy.codehomotopy import fttcTOrep
from homotopydecoding.code.codes import Code
from homotopydecoding.code.quantumcode import ToricCode
from homotopydecoding.code.classiccode import RepetitionCode
from homotopydecoding.decoder.algorithms import MWPM
from homotopydecoding.decoder.homotopydecoder import FullRank

DISTANCES = [11, 13, 15, 17, 19]
LENGTH = 19  # fixed size
PROBABILITIES = np.linspace(0.006, 0.02, 10)
BATCH_RUNS = int(sys.argv[1]) if len(sys.argv) > 1 else 10_000


def build(distance, probability):
    length = LENGTH
    homSec = fttcTOrep(length, distance)
    fttc = Code.from_complex(homSec.section.source, distance)
    rep = RepetitionCode(distance)
    tc = ToricCode(length, length)

    decoder = FullRank(homSec, rep.complex, tc.complex, 1, MWPM(rep.H, probability))
    return fttc, decoder


if __name__ == "__main__":
    for distance in DISTANCES:
        for probability in PROBABILITIES:
            code, decoder = build(distance, probability)
            _, _, _, invalids, failures = simulate_decoding(distance, probability, BATCH_RUNS, code, decoder, None)
            print(f"d = {distance}, p = {probability:.4g}: failures {failures}/{BATCH_RUNS}, invalids {invalids}", flush=True)
