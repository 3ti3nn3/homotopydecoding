from homotopydecoding.homotopy.codehomotopy import *
from homotopydecoding.code.quantumcode import ColorCode
from homotopydecoding.code.codes import Code
import pymatching
from homotopydecoding.decoder.algorithms import BPOSD, BPRelay
from homotopydecoding.decoder.homtopydecoder import Homotopy
from homotopydecoding.simulation import simulate_decoding
from ldpc import mod2, code_util

# def main1():

#     distance = 6

#     homSecCCtoTC, gBlue, gGreen = ccTOtc(distance)
#     cc = homSecCCtoTC.section.source
#     tc = homSecCCtoTC.section.target
#     pcm = cc.differential(0).morphism.toarray()
#     g = homSecCCtoTC.section
#     gPrime = homSecCCtoTC.retraction
#     homotopy = homSecCCtoTC.homotopy

#     def homotopyAt(k):
#         if 0 <= k < len(homotopy):
#             return homotopy[k]
#         return VectorSpaceMorphismF2.zero(cc.chain(k), cc.chain(k + 1))

#     # logical operator
#     logOp = cc.homology_inclusion(1).morphism.transpose().toarray()[0]
#     dimA1 = len(np.nonzero(logOp)[0])
#     suppLogOp = np.nonzero(logOp)[0]

#     imageLogOp = (pcm @ logOp)
#     dimA0 = len(np.nonzero(imageLogOp)[0])
#     suppImageLogOp = np.nonzero(imageLogOp)[0]

#     # auxilary system
#     A0 = VectorSpaceF2(dimA0)
#     A1 = VectorSpaceF2(dimA1)
#     pcmRes = pcm[np.ix_(suppImageLogOp, suppLogOp)]
#     A = ChainComplex([A0, A1], [VectorSpaceMorphismF2(A1, A0, pcmRes)])

#     # morphism
#     f0 = VectorSpaceMorphismF2(A0, cc.chain(0), np.eye(cc.chain(0).dimension)[:, suppImageLogOp])
#     f1 = VectorSpaceMorphismF2(A1, cc.chain(1), np.eye(cc.chain(1).dimension)[:, suppLogOp])
#     f = ChainMorphism(A, cc, [f0, f1])

#     gBluef = gBlue.times(f)
#     gGreenf = gGreen.times(f)


#     print("-" * 60)
#     print("dimension color code ")
#     for c in cc.chains: 
#         print(c.dimension)

#     print("-" * 60)
#     print("dimension blue kernel")
#     kernel = gBluef.kernel()

#     for k in kernel.source.chains:
#         print(k.dimension)

#     print("-" * 60)
#     print("dimension green kernel")
#     kernel = gGreenf.kernel()

#     for k in kernel.source.chains:
#         print(k.dimension)

#     print("-" * 60)
#     print("dimension auxiliary system") 
#     for s in gBluef.source.chains: 
#         print(s.dimension)

#     print("-" * 60)
#     print("dimension auxiliary system") 
#     for s in gGreenf.source.chains: 
#         print(s.dimension)

#     print("-" * 60)
#     print("column weight/row weight")
#     H = gGreenf.target.differential(1).morphism
#     print(np.sum(H, axis=1))
#     print(np.sum(H, axis=0))


# def main2(): 

#     distance = 6

#     homSecCCtoTC, gBlue, gGreen = ccTOtc(distance)
#     cc = homSecCCtoTC.section.source
#     tc = homSecCCtoTC.section.target
#     pcm = cc.differential(0).morphism.toarray()
#     g = homSecCCtoTC.section
#     gPrime = homSecCCtoTC.retraction
#     homotopy = homSecCCtoTC.homotopy

#     def homotopyAt(k):
#         if 0 <= k < len(homotopy):
#             return homotopy[k]
#         return VectorSpaceMorphismF2.zero(cc.chain(k), cc.chain(k + 1))

#     # logical operator
#     logOp = cc.homology_inclusion(1).morphism.transpose().toarray()[0]
#     dimA1 = len(np.nonzero(logOp)[0])
#     suppLogOp = np.nonzero(logOp)[0]

#     imageLogOp = (pcm @ logOp)
#     dimA0 = len(np.nonzero(imageLogOp)[0])
#     suppImageLogOp = np.nonzero(imageLogOp)[0]

#     # auxilary system
#     A0 = VectorSpaceF2(dimA0)
#     A1 = VectorSpaceF2(dimA1)
#     pcmRes = pcm[np.ix_(suppImageLogOp, suppLogOp)]
#     A = ChainComplex([A0, A1], [VectorSpaceMorphismF2(A1, A0, pcmRes)])

#     # morphism
#     f0 = VectorSpaceMorphismF2(A0, cc.chain(0), np.eye(cc.chain(0).dimension)[:, suppImageLogOp])
#     f1 = VectorSpaceMorphismF2(A1, cc.chain(1), np.eye(cc.chain(1).dimension)[:, suppLogOp])
#     f = ChainMorphism(A, cc, [f0, f1])  


# def main3():
#     distance =6 
#     homSecCCtoTC, gBlue, gGreen = ccTOtc(distance)
#     cc = homSecCCtoTC.section.source
#     tc = homSecCCtoTC.section.target
#     pcm = cc.differential(0).morphism.toarray()
#     g = homSecCCtoTC.section
#     gPrime = homSecCCtoTC.retraction
#     homotopy = homSecCCtoTC.homotopy

#     def homotopyAt(k):
#         if 0 <= k < len(homotopy):
#             return homotopy[k]
#         return VectorSpaceMorphismF2.zero(cc.chain(k), cc.chain(k + 1))

#     # logical operator
#     logOp = cc.homology_inclusion(1).morphism.transpose().toarray()[0]
#     dimA1 = len(np.nonzero(logOp)[0])
#     suppLogOp = np.nonzero(logOp)[0]

#     imageLogOp = (pcm @ logOp)
#     dimA0 = len(np.nonzero(imageLogOp)[0])
#     suppImageLogOp = np.nonzero(imageLogOp)[0]

#     # auxilary system
#     A0 = VectorSpaceF2(dimA0)
#     A1 = VectorSpaceF2(dimA1)
#     pcmRes = pcm[np.ix_(suppImageLogOp, suppLogOp)]
#     A = ChainComplex([A0, A1], [VectorSpaceMorphismF2(A1, A0, pcmRes)])

#     # morphism
#     f0 = VectorSpaceMorphismF2(A0, cc.chain(0), np.eye(cc.chain(0).dimension)[:, suppImageLogOp])
#     f1 = VectorSpaceMorphismF2(A1, cc.chain(1), np.eye(cc.chain(1).dimension)[:, suppLogOp])
#     f = ChainMorphism(A, cc, [f0, f1])

#     # f.image_cokernel_split()

#     g = homSecCCtoTC.section

#     gf = g.times(f)

#     _, _, p, _ = gf.image_cokernel_split()

#     coker = p.target    

#     print("-" * 60)
#     print("column weight/row weight")
#     H = coker.differential(1).morphism
#     print(np.sum(H, axis=1))
#     print(np.sum(H, axis=0))

#     print(H.toarray())


# def main4():

#     distance = 9
#     probability = 0.01

#     tc = ToricCode(distance, distance).complex
#     H = tc.differential(0).morphism.toarray()

#     logOp = tc.homology_inclusion(1).morphism.transpose().toarray()[0]
#     dimA1 = len(np.nonzero(logOp)[0])
#     suppLogOp = np.nonzero(logOp)[0]

#     imageLogOp = (H @ logOp) 
#     dimA0 = len(np.nonzero(imageLogOp)[0])
#     suppImageLogOp = np.nonzero(imageLogOp)[0]

#     A0 = VectorSpaceF2(dimA0)
#     A1 = VectorSpaceF2(dimA1)
#     HRes = H[np.ix_(suppImageLogOp, suppLogOp)]

#     A = ChainComplex([A0, A1], [VectorSpaceMorphismF2(A1, A0, HRes)])

#     f0 = VectorSpaceMorphismF2(A0, tc.chain(0), np.eye(tc.chain(0).dimension)[:, suppImageLogOp])
#     f1 = VectorSpaceMorphismF2(A1, tc.chain(1), np.eye(tc.chain(1).dimension)[:, suppLogOp])
#     f = ChainMorphism(A, tc, [f0, f1])

#     assert mod2.kernel(f0.morphism).shape[0] == 0 and mod2.kernel(f1.morphism).shape[0] == 0, "f is assumed to be injective"

#     X = build_mapping_cone_grid(f)
    
#     sdrPert = X.apply_hpl()
#     homSec = sdrPert.perturbedHomotopySection 

#     cone = f.cone()

#     print("=" * 60)
#     print("column weight/row weight")
#     pcm = cone.differential(0).morphism
#     print("-" * 60)
#     print("shape: ", pcm.shape)
#     print("-" * 60)
#     print("row weight", np.sum(pcm, axis=1))
#     print("-" * 60)   
#     print("colum weight: ", np.sum(pcm, axis=0))

#     weights = np.log((1 - probability) / probability)
#     pcmSparse = csr_matrix(pcm)
#     matching = pymatching.Matching.from_check_matrix(pcmSparse, weights=weights)

#     assert cone.compare(homSec.section.source)

#     print("=" * 60)
#     print("column weight/row weight")
#     pcm1 = homSec.section.target.differential(0).morphism
#     print("-" * 60)
#     print("shape: ", pcm.shape)
#     print("-" * 60)
#     print("row weight", np.sum(pcm1, axis=1))
#     print("-" * 60)
#     print("colum weight: ", np.sum(pcm1, axis=0))

#     weights = np.log((1 - probability) / probability)
#     pcm1Sparse = csr_matrix(pcm1)
#     matching = pymatching.Matching.from_check_matrix(pcm1Sparse, weights=weights)

#     # both matchabl


def main5(): 

    gross = GrossCode()
    probability = 0.001

    # Relay-BP parameters, Table 7
    bprelay = BPRelay(
        gross.H,
        probability,
        num_sets=600,
        pre_iter=80,
        set_max_iter=60,
        stop_nconv=5,
        gamma0=0.875,
        alpha=1,
    )

    d, p, N, f, ef = simulate_decoding(
        distance=12, 
        probability=0.001, 
        runs=10_000, 
        code=gross,
        decoder=bprelay,
        logger=None
    )

    print(d, "\n", p, "\n", N, "\n", f, "\n", ef)
    print("-" * 60)

    kernelBasis = mod2.kernel(gross.H)
    # print(kernelBasis.toarray())
    print("rows = kernel basis vectors; row weight = that cycle's weight (not yet minimal)")

    if kernelBasis.shape[0] <= 20:
        minWeight = code_util.compute_exact_code_distance(gross.H)
        print(f"exact minimum cycle weight: {minWeight}")
    else:
        minWeight, numSamples, minWeightWords = code_util.estimate_code_distance(gross.H, timeout_seconds=2.0)
        print(f"estimated minimum cycle weight: {minWeight} (searched {numSamples} combinations)")

    print("=" * 60)

    homSec, _ = grossmcTOcoker()
    bprelay = BPRelay(
        homSec.section.target.differential(0).morphism,
        probability,
        num_sets=600,
        pre_iter=80,
        set_max_iter=60,
        stop_nconv=5,
        gamma0=0.875,
        alpha=1,
    )
    homDecoder = Homotopy(homSec, 1, bprelay)
    coneCode = Code.from_complex(homSec.section.source, 12)

    d, p, N, f, ef = simulate_decoding(
        distance=12,
        probability=0.001,
        runs=10_000,
        code=coneCode,
        decoder=homDecoder,
        logger=None
    )

    print(d, "\n", p, "\n", N, "\n", f, "\n", ef)
    print("-" * 60)

    H = homSec.section.target.differential(0).morphism.toarray()
    kernelBasis = mod2.kernel(H)
    # print(kernelBasis)
    print("rows = kernel basis vectors; row weight = that cycle's weight (not yet minimal)")

    # min-weight nonzero cycle, i.e. code distance of ker(H): brute force is exponential in
    # kernel dimension, so use the exact search only while that's small, else a timed estimate.
    if kernelBasis.shape[0] <= 20:
        minWeight = code_util.compute_exact_code_distance(H)
        print(f"exact minimum cycle weight: {minWeight}")
    else:
        minWeight, numSamples, minWeightWords = code_util.estimate_code_distance(H, timeout_seconds=2.0)
        print(f"estimated minimum cycle weight: {minWeight} (searched {numSamples} combinations)")

    print("=" * 60)

    homSec, _ = grossmcTOcoker()
    bprelay = BPRelay(
        homSec.section.source.differential(0).morphism,
        probability,
        num_sets=600,
        pre_iter=80,
        set_max_iter=60,
        stop_nconv=5,
        gamma0=0.875,
        alpha=1,
    )
    coneCode = Code.from_complex(homSec.section.source, 12)

    d, p, N, f, ef = simulate_decoding(
        distance=12,
        probability=0.001,
        runs=10_000,
        code=coneCode,
        decoder=bprelay,
        logger=None
    )

    print(d, "\n", p, "\n", N, "\n", f, "\n", ef)

    print("-" * 60)

    kernelBasis = mod2.kernel(coneCode.H)
    # print(kernelBasis.toarray())
    print("rows = kernel basis vectors; row weight = that cycle's weight (not yet minimal)")

    if kernelBasis.shape[0] <= 20:
        minWeight = code_util.compute_exact_code_distance(coneCode.H)
        print(f"exact minimum cycle weight: {minWeight}")
    else:
        minWeight, numSamples, minWeightWords = code_util.estimate_code_distance(coneCode.H, timeout_seconds=2.0)
        print(f"estimated minimum cycle weight: {minWeight} (searched {numSamples} combinations)")


def main6(): 

    probability = 0.001
    gross = GrossCode().complex
    rep = RepititionCode(12).complex.dual()

    ftgross = Code.from_complex(gross.otimes(rep), 12)

    # Relay-BP parameters, Table 7
    bprelay = BPRelay(
        ftgross.H,
        probability,
        num_sets=600,
        pre_iter=80,
        set_max_iter=60,
        stop_nconv=5,
        gamma0=0.875,
        alpha=1,
    )

    d, p, N, f, ef = simulate_decoding(
        distance=12, 
        probability=0.001, 
        runs=10_000, 
        code=ftgross,
        decoder=bprelay,
        logger=None
    )

    print(d, "\n", p, "\n", N, "\n", f, "\n", ef)
    print("-" * 60)

    kernelBasis = mod2.kernel(ftgross.H)
    # print(kernelBasis.toarray())
    print("rows = kernel basis vectors; row weight = that cycle's weight (not yet minimal)")

    if kernelBasis.shape[0] <= 20:
        minWeight = code_util.compute_exact_code_distance(ftgross.H)
        print(f"exact minimum cycle weight: {minWeight}")
    else:
        minWeight, numSamples, minWeightWords = code_util.estimate_code_distance(ftgross.H, timeout_seconds=2.0)
        print(f"estimated minimum cycle weight: {minWeight} (searched {numSamples} combinations)")

    print("=" * 60)

    repH = rep.homology_complex()
    ftgrossH = Code.from_complex(gross.otimes(repH), 12)
    
    # Relay-BP parameters, Table 7
    bprelay = BPRelay(
        ftgrossH.H,
        probability,
        num_sets=600,
        pre_iter=80,
        set_max_iter=60,
        stop_nconv=5,
        gamma0=0.875,
        alpha=1,
    )

    d, p, N, f, ef = simulate_decoding(
        distance=12, 
        probability=0.001, 
        runs=10_000, 
        code=ftgrossH,
        decoder=bprelay,
        logger=None
    )

    print(d, "\n", p, "\n", N, "\n", f, "\n", ef)
    print("-" * 60)

    kernelBasis = mod2.kernel(ftgrossH.H)
    # print(kernelBasis.toarray())
    print("rows = kernel basis vectors; row weight = that cycle's weight (not yet minimal)")

    if kernelBasis.shape[0] <= 20:
        minWeight = code_util.compute_exact_code_distance(ftgrossH.H)
        print(f"exact minimum cycle weight: {minWeight}")
    else:
        minWeight, numSamples, minWeightWords = code_util.estimate_code_distance(ftgrossH.H, timeout_seconds=2.0)
        print(f"estimated minimum cycle weight: {minWeight} (searched {numSamples} combinations)")

    print("=" * 60)


if __name__ == "__main__":
    main6()

