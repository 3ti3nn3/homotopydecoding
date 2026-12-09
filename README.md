# homotopydecoding

Homotopy decoders for CSS codes, the numerical backend of the paper *A General Framework for Decoding Equivalences*.

A homotopy equivalence between two codes turns a decoder of one code into a decoder of the other.
Let $f\colon B \to A$ and $g\colon A \to B$ be chain maps with $g_1 f_1 - \mathrm{id} = h_0 \partial_1 + \partial_2 h_1$.
If $D_A$ decodes $A$, then

$$D_B = g_1 \circ D_A \circ f_0 - h_0$$

decodes $B$ (Theorems 2 and 3 of the paper).
To decode a syndrome $s$ of $B$, the decoder maps $s$ to $A$ with $f_0$, decodes it there, maps the correction back with $g_1$ and subtracts $h_0(s)$.

## Installation

```
git clone https://github.com/3ti3nn3/homotopydecoding
cd homotopydecoding
pip install -e .
```

## Usage

The following example decodes the triangular-lattice toric code by minimum-weight perfect matching (MWPM) on the square-lattice toric code:

```python
from homotopydecoding.homotopy.codehomotopy import tctriangleTOtcsquare
from homotopydecoding.code.codes import Code
from homotopydecoding.decoder.algorithms import MWPM
from homotopydecoding.decoder.homotopydecoder import Homotopy
from homotopydecoding.simulation import simulate_decoding

distance, p, shots = 11, 0.03, 10_000

homSec, _, _ = tctriangleTOtcsquare(distance)
homSec = homSec.vectorspacesf2()
B = Code.from_complex(homSec.section.source, distance)  # triangular lattice: the code to decode
A = Code.from_complex(homSec.section.target, distance)  # square lattice: the code with a decoder

decoder = Homotopy(homSec, 1, MWPM(A.H, p))  # D_B = g_1 D_A f_0 - h_0

_, _, _, invalids, failures = simulate_decoding(distance, p, shots, B, decoder, None)
```

`decoder.decode(syndromes)` decodes a batch of syndromes of $B$, one per row.

A homotopy equivalence `homSec` holds $f$ (`homSec.section`), $g$ (`homSec.retraction`) and the homotopy $h$.
`section.source` is the code $B$ to decode, `section.target` is the code $A$ with a decoder.
The homotopy equivalences used in the paper are built in `homotopy/codehomotopy.py`.

## Package

| module | content |
|---|---|
| `category` | chain complexes and chain maps over $\mathbb{F}_2$ and Laurent polynomials |
| `code` | toric, color, surface, Hamming, repetition, quantum Tanner and lifted product codes |
| `homotopy` | homotopy equivalences, the homological perturbation lemma, the equivalences of the paper (`codehomotopy.py`) |
| `decoder/algorithms.py` | decoders for $A$: `MWPM` (PyMatching), `BP`, `BPOSD` (`ldpc`), `HammingLookUp` |
| `decoder/homotopydecoder.py` | the homotopy decoders below |
| `simulation.py` | Monte Carlo simulation of i.i.d. bit-flip noise |

## Homotopy decoders and the paper

| decoder | what it decodes | paper |
|---|---|---|
| `Homotopy` | $D_B = g_1 D_A f_0 - h_0$ | Theorems 2, 3; Corollary 1 for tensor products |
| `DirectSum` | $A = \bigoplus_r A_r$: each summand is decoded with its own decoder, e.g. the color code via two toric codes | Theorem 2 |
| `DirectSumOtimes` | `DirectSum` tensored with $\mathrm{Rep}(t)^*$, e.g. the color code fault complex | Proposition 2, Corollary 1 |
| `TensorF2` | $\mathbb{F}_2^m \otimes Q$ as $m$ independent copies of $Q$ | Proposition 4 |
| `FullRank` | $Q \otimes C$ via $H(Q) \otimes C$ with a decoder of the classical code $C$ | Propositions 9, 5 |

## Figures

The folder `simulations/` holds one script per simulation in the paper.
Each script runs one round of the simulation and prints the results: `python simulations/<script>.py [shots]`.
Each figure has `*_scan.py` scripts, which scan $p$ on a log scale, and most also have `*_threshold.py` scripts, which resolve $p$ around the threshold.

| figure | codes | decoder | scripts |
|---|---|---|---|
| 1 | (a) [[288,10,20]] Tanner fault complex, (b) $\mathrm{TC} \otimes \mathrm{Ham}^*$ | `Homotopy` | `tanner_288_10_bp_comparison`, `toric_hamming_to_toric_*` |
| 2 | triangular ↔ square toric code | `Homotopy` + MWPM | `triangular_to_square_*`, `square_to_triangular_*` |
| 3 | color code, code capacity noise | `DirectSum` + MWPM | `color_code_capacity_*` |
| 4 | color code, phenomenological noise | `DirectSumOtimes` + MWPM | `color_phenomenological_*` |
| 5 | [[108,2,12]], [[288,10,20]] Tanner fault complexes | `Homotopy` + BP / BP+OSD | `tanner_108_2_bp_comparison`, `tanner_288_10_bp_comparison` |
| 6 | $\mathrm{TC}(\ell) \otimes \mathrm{Rep}^*$, growing and fixed length | `Homotopy` + MWPM | `toric_repetition_to_toric_scan`, `toric_fixed_repetition_to_toric_*` |
| 7 | $\mathrm{TC} \otimes \mathrm{Rep}(\ell)$, growing and fixed toric code | `FullRank` + MWPM | `toric_repetition_to_repetition_scan`, `fixed_toric_repetition_to_repetition_*` |
| 8 | (a) $\mathrm{TC} \otimes \mathrm{Ham}$, (b) $\mathrm{TC} \otimes \mathrm{Ham}^*$ | (a) `FullRank` + lookup table, (b) `Homotopy` + MWPM | `toric_hamming_to_hamming_scan`, `toric_hamming_to_toric_*` |
| appendix | honeycomb ↔ square toric code | `Homotopy` + MWPM | `honeycomb_to_square_*`, `square_to_honeycomb_*` |

In figures 6–8, a threshold appears when the chain maps have bounded column and row weights (threshold transfer, Theorem 7 and Corollary 4).
