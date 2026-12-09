"""
Toric code on the square lattice, decoded with MWPM on the honeycomb lattice: around the threshold.

One round of simulations: BATCH_RUNS shots per (distance, probability), printed to the terminal.
usage: python square_to_honeycomb_threshold.py [batch_runs]
"""
import sys

import numpy as np

from homotopydecoding.simulation import simulate_decoding
from homotopydecoding.homotopy.codehomotopy import tcsquareTOtchoney
from homotopydecoding.code.codes import Code
from homotopydecoding.decoder.algorithms import MWPM
from homotopydecoding.decoder.homotopydecoder import Homotopy

DISTANCES = [11, 13, 15, 17, 19]
PROBABILITIES = np.linspace(0.0805, 0.1105, 10)
BATCH_RUNS = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000


def build(distance, probability):
    homSec, _, _ = tcsquareTOtchoney(distance)
    homSec = homSec.vectorspacesf2()
    square = Code.from_complex(homSec.section.source, distance)
    honeycomb = Code.from_complex(homSec.section.target, distance)

    decoder = Homotopy(homSec, 1, MWPM(honeycomb.H, probability))
    return square, decoder


if __name__ == "__main__":
    for distance in DISTANCES:
        for probability in PROBABILITIES:
            code, decoder = build(distance, probability)
            _, _, _, invalids, failures = simulate_decoding(distance, probability, BATCH_RUNS, code, decoder, None)
            print(f"d = {distance}, p = {probability:.4g}: failures {failures}/{BATCH_RUNS}, invalids {invalids}", flush=True)
