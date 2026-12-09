"""
Color code under code capacity noise, decoded with MWPM on two toric codes: around the threshold.

One round of simulations: BATCH_RUNS shots per (distance, probability), printed to the terminal.
usage: python color_code_capacity_threshold.py [batch_runs]
"""
import sys

import numpy as np

from homotopydecoding.simulation import simulate_decoding
from homotopydecoding.homotopy.codehomotopy import ccTOtc
from homotopydecoding.code.codes import Code
from homotopydecoding.decoder.algorithms import MWPM
from homotopydecoding.decoder.homotopydecoder import DirectSum

DISTANCES = [9, 15, 21, 27]  # lattice size l, the distance of the color code is 4l/3
PROBABILITIES = np.linspace(0.0525, 0.0555, 10)
BATCH_RUNS = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000


def build(distance, probability):
    homSec, ccTOtcBlue, ccTOtcGreen = ccTOtc(distance)
    cc = Code.from_complex(homSec.section.source, distance)
    tcBlue = Code.from_complex(ccTOtcBlue.target, distance)
    tcGreen = Code.from_complex(ccTOtcGreen.target, distance)

    mwpms = [MWPM(tcBlue.H, probability), MWPM(tcGreen.H, probability)]
    decoder = DirectSum(homSec, 1, mwpms, [ccTOtcBlue, ccTOtcGreen])
    return cc, decoder


if __name__ == "__main__":
    for distance in DISTANCES:
        for probability in PROBABILITIES:
            code, decoder = build(distance, probability)
            _, _, _, invalids, failures = simulate_decoding(distance, probability, BATCH_RUNS, code, decoder, None)
            print(f"d = {distance}, p = {probability:.4g}: failures {failures}/{BATCH_RUNS}, invalids {invalids}", flush=True)
