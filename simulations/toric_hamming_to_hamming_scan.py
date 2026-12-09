"""
Toric code (x) Hamming code, decoded with a lookup table on the Hamming code: scan.

One round of simulations: BATCH_RUNS shots per (distance, probability), printed to the terminal.
usage: python toric_hamming_to_hamming_scan.py [batch_runs]
"""
import sys

import numpy as np

from homotopydecoding.simulation import simulate_decoding
from homotopydecoding.homotopy.codehomotopy import tchammingTOhamming
from homotopydecoding.code.codes import Code
from homotopydecoding.code.quantumcode import ToricCode
from homotopydecoding.code.classiccode import HammingCode
from homotopydecoding.decoder.algorithms import HammingLookUp
from homotopydecoding.decoder.homotopydecoder import FullRank

DISTANCES = [11, 13, 15, 17, 19]
PROBABILITIES = np.logspace(np.log10(2e-4), np.log10(2e-2), 10)
BATCH_RUNS = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000


def build(distance, probability):
    homSec = tchammingTOhamming(distance)
    tch = Code.from_complex(homSec.section.source, distance)
    tc = ToricCode(distance, distance).complex
    hamming = HammingCode().complex

    decoder = FullRank(homSec, hamming, tc, 1, HammingLookUp())
    return tch, decoder


if __name__ == "__main__":
    for distance in DISTANCES:
        for probability in PROBABILITIES:
            code, decoder = build(distance, probability)
            _, _, _, invalids, failures = simulate_decoding(distance, probability, BATCH_RUNS, code, decoder, None)
            print(f"d = {distance}, p = {probability:.4g}: failures {failures}/{BATCH_RUNS}, invalids {invalids}", flush=True)
