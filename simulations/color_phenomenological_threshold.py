"""
Color code memory experiment under phenomenological noise, decoded with MWPM on two toric code
memory experiments: around the threshold.

One round of simulations: BATCH_RUNS shots per (distance, probability), printed to the terminal.
usage: python color_phenomenological_threshold.py [batch_runs]
"""
import sys

import numpy as np

from homotopydecoding.simulation import simulate_decoding
from homotopydecoding.homotopy.codehomotopy import memftccTOfttc, ccTOtc
from homotopydecoding.code.codes import Code
from homotopydecoding.code.classiccode import RepetitionCode
from homotopydecoding.decoder.algorithms import MWPM
from homotopydecoding.decoder.homotopydecoder import DirectSumOtimes

DISTANCES = [9, 15, 21, 27]  # lattice size l, the distance of the color code is 4l/3
PROBABILITIES = np.linspace(0.0138, 0.0158, 10)
BATCH_RUNS = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000


def build(distance, probability):
    length = 2 * 4 * distance // 3  # number of measurement rounds
    homSec, ftccTOfttcBlue, ftccTOfttcGreen = memftccTOfttc(distance, length)
    ftcc = Code.from_complex(homSec.section.source, distance)
    fttcBlue = Code.from_complex(ftccTOfttcBlue.target, distance)
    fttcGreen = Code.from_complex(ftccTOfttcGreen.target, distance)
    rep = RepetitionCode(length).complex.dual()

    # plain toric codes: DirectSumOtimes needs them for the block layout of the corrections
    _, ccTOtcBlue, ccTOtcGreen = ccTOtc(distance)

    mwpms = [MWPM(fttcBlue.H, probability), MWPM(fttcGreen.H, probability)]
    decoder = DirectSumOtimes(
        homSec, 1, mwpms, [ftccTOfttcBlue, ftccTOfttcGreen], [ccTOtcBlue.target, ccTOtcGreen.target], rep
    )
    return ftcc, decoder


if __name__ == "__main__":
    for distance in DISTANCES:
        for probability in PROBABILITIES:
            code, decoder = build(distance, probability)
            _, _, _, invalids, failures = simulate_decoding(distance, probability, BATCH_RUNS, code, decoder, None)
            print(f"d = {distance}, p = {probability:.4g}: failures {failures}/{BATCH_RUNS}, invalids {invalids}", flush=True)
