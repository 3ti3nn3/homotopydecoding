import time
import platform
import resource
import numpy as np
from ldpc import mod2
from scipy.sparse import csr_matrix


# running decoding simulations
def peak_rss_gb():
    """
    Peak resident set size of this process since it started, including the C buffers of numpy/scipy. It never
    decreases, so comparing it before and after a block shows whether the block raised the peak.

    RETURN
        peakRssGb (float): peak RSS in GB
    """
    maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    unit = 1024 if platform.system() == "Linux" else 1
    return maxrss * unit / 1024**3


def simulate_decoding(distance: int, probability: float, runs: int, code, decoder, logger):
    """
    Simulates decoding of independent bit flip errors: draws errors, computes the syndromes, decodes them and counts
    the corrections with a wrong syndrome (invalid) or a nontrivial logical class (failures).

    PARAMETERS
        distance (int): distance of the code, only returned for bookkeeping
        probability (float): error probability per qubit
        runs (int): number of error-syndrome-correction rounds
        code (Code): quantum error correction code
        decoder (Decoder): decoder
        logger (logging.Logger | None): progress logger, None disables logging
    RETURN
        distance (int): distance
        probability (float): error probability
        runs (int): number of runs
        invalids (int): number of corrections with a wrong syndrome
        failures (int): number of logical failures
    """
    def log(msg):
        """
        Logs msg if there is a logger.
        """
        if logger is not None:
            logger.info(msg)

    log("-" * 60)
    log(f"""Simulations parameters:
        \tdistance = {distance}
        \tprobability = {probability}
        \truns = {runs}""")
    log("-" * 60)

    H = csr_matrix(code.H)
    N = csr_matrix(mod2.kernel(code.complex.differential(code.qLevel).morphism.transpose()))
    dimQ1 = code.complex.chain(code.qLevel).dimension


    # draw errors
    startTimes = time.perf_counter()
    startPeakRss = peak_rss_gb()

    total = dimQ1 * runs
    if total == 0 or probability <= 0:
        errors = csr_matrix((runs, dimQ1), dtype=np.uint8)
    elif probability >= 1:
        errors = csr_matrix(np.ones((runs, dimQ1), dtype=np.uint8))
    else:
        indexDtype = np.int32 if total < np.iinfo(np.int32).max else np.int64
        rowChunks = []
        colChunks = []
        cursor = -1
        batch = max(int(total * probability * 1.05), 64)
        while cursor < total - 1:
            gaps = np.random.geometric(probability, size=batch)
            candidates = cursor + np.cumsum(gaps)
            inRange = candidates < total
            positions = candidates[inRange].astype(indexDtype)
            rows, cols = np.divmod(positions, dimQ1)
            rowChunks.append(rows)
            colChunks.append(cols)
            if inRange.all():
                cursor = candidates[-1]
                batch *= 2
            else:
                break

        rows = np.concatenate(rowChunks) if rowChunks else np.array([], dtype=indexDtype)
        cols = np.concatenate(colChunks) if colChunks else np.array([], dtype=indexDtype)
        del rowChunks, colChunks
        data = np.ones(rows.size, dtype=np.uint8)

        # cursor + cumsum(gaps) is strictly increasing, so rows/cols come out already
        # sorted with no duplicates - build the CSR structure directly instead of
        # going through coo_matrix, which would re-sort/dedupe everything a second time.
        indptr = np.zeros(runs + 1, dtype=indexDtype)
        indptr[1:] = np.cumsum(np.bincount(rows, minlength=runs))
        errors = csr_matrix((data, cols, indptr), shape=(runs, dimQ1))

    runtime = time.perf_counter() - startTimes
    endPeakRss = peak_rss_gb()
    log(f"Drawing errors finished in {runtime:.3f}s, peak RSS {startPeakRss:.1f} GB -> {endPeakRss:.1f} GB")

    # compute syndrome
    start = time.perf_counter()
    startPeakRss = peak_rss_gb()

    syndromes = errors @ H.T
    syndromes.data %= 2
    syndromes.eliminate_zeros()

    runtime = time.perf_counter() - start
    endPeakRss = peak_rss_gb()
    log(f"Syndrome calculation finished in {runtime:.3f}s, peak RSS {startPeakRss:.1f} GB -> {endPeakRss:.1f} GB")

    # compute correction
    start = time.perf_counter()
    startPeakRss = peak_rss_gb()

    corrections = csr_matrix(decoder.decode(syndromes))

    runtime = time.perf_counter() - start
    endPeakRss = peak_rss_gb()
    log(f"Correction calculation finished in {runtime:.3f}s, peak RSS {startPeakRss:.1f} GB -> {endPeakRss:.1f} GB")

    # check correction
    start = time.perf_counter()
    startPeakRss = peak_rss_gb()

    difference = corrections - errors
    difference.data %= 2
    difference.eliminate_zeros()

    # check syndromes
    differenceSyndrome = difference @ H.T
    differenceSyndrome.data %= 2
    differenceSyndrome.eliminate_zeros()
    invalids = (differenceSyndrome.getnnz(axis=1) > 0).sum()

    # check error correcion class
    coset = difference @ N.T
    coset.data %= 2
    coset.eliminate_zeros()
    failures = (coset.getnnz(axis=1) > 0).sum()

    runtime = time.perf_counter() - start
    endPeakRss = peak_rss_gb()
    log(f"Checking correction finished in {runtime:.3f}s, peak RSS {startPeakRss:.1f} GB -> {endPeakRss:.1f} GB")

    return distance, probability, runs, invalids, failures
