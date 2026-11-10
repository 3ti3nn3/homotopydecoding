import time
import math
import platform
import resource
import sinter
import numpy as np
import matplotlib.pyplot as plt
from ldpc import mod2
from scipy.sparse import csr_matrix
from scipy.optimize import curve_fit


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


# fitting the threshold and formatting the fitted values
def fit_curves(probabilities: list[float], distances: list[int], failures: list[int], runs: list[int]): 
    """
    Fits the failure rates with A + B x + C x^2, x = (p - pT) d^(1/nu), starting from the median probability as
    threshold guess, since scipy's default of 1 lets the fit collapse.

    PARAMETERS
        probabilities (list[float]): error probabilities, shape (n,)
        distances (list[int]): distances, shape (n,)
        failures (list[int]): numbers of logical failures, shape (n,)
        runs (list[int]): numbers of runs, shape (n,)
    RETURN
        pFail (function): fit function
        popt (np.ndarray): fitted A, B, C, pT, nu
        pcov (np.ndarray): their covariance
    """
    failureRate = [f/n for f, n in zip(failures, runs)]

    def pFail(var, A, B, C, pT, nu):
        """
        The fit function A + B x + C x^2 with x = (p - pT) d^(1/nu).
        """
        p, d = var
        x = (p - pT) * d**(1/nu)
        return A + B * x + C * x**2

    # scipy defaults every parameter to 1, which is nowhere near pT for most datasets and lets the fit
    # collapse to a degenerate minimum (nu -> 0, B, C -> 0). The median probability is a robust threshold
    # guess for "detail" data, which is deliberately taken zoomed in around the threshold.
    p0 = [sum(failureRate) / len(failureRate), 0, 0, sorted(probabilities)[len(probabilities) // 2], 1]
    popt, pcov = curve_fit(pFail, (probabilities, distances), failureRate, p0=p0, maxfev=int(10e6))

    return pFail, popt, pcov


def format(x, xErr):
    """
    Formats x +- xErr as LaTeX '(x \\pm xErr) \\cdot 10^{exp}' with one significant digit of the error, or as
    'x \\pm xErr' if exp is 0.

    PARAMETERS
        x (float): value, nonzero
        xErr (float): its error, positive
    RETURN
        text (str): the formatted value
    """
    if xErr <= 0:
        raise ValueError("xErr must be positive")
    if x == 0:
        raise ValueError("x must be nonzero")

    exponent = math.floor(math.log10(abs(x)))
    scale = 10 ** exponent

    xS = x / scale
    xErrS = xErr / scale

    sig_figs = 1
    err_exp = math.floor(math.log10(abs(xErrS)))
    decimals = max(sig_figs - 1 - err_exp, 0)

    xStr = f"{round(xS, decimals):.{decimals}f}"
    xErrStr = f"{round(xErrS, decimals):.{decimals}f}"

    if exponent == 0:
        return f"{xStr} \\pm {xErrStr}"

    return f"({xStr} \\pm {xErrStr}) \\cdot 10^{{{exponent}}}"


# curve data and matplotlib figures of the simulation results
def scan_data(probabilities: list[float], distances: list[int], failures: list[float], runs: list[int], methods: list[str] | None = None, max_likelihood_factor: float = 1e3):
    """
    The curves of a scan plot as sinter.plot_error_rate draws them (best estimate and asymmetric error band), to
    recreate the plot with full control, e.g. with pgfplots.

    PARAMETERS
        probabilities (list[float]): probabilities, shape (n,)
        distances (list[int]): distances, shape (n,)
        failures (list[float]): numbers of logical failures, shape (n,)
        runs (list[int]): numbers of runs, shape (n,)
        methods (list[str] | None): method of each point, shape (n,), None to distinguish curves by distance only
        max_likelihood_factor (float): width of the error band, as sinter's highlight_max_likelihood_factor
    RETURN
        data (dict): {key: {"x": p, "y": pf, "yerr_minus": pf - low, "yerr_plus": high - pf}} sorted by p, key d or
            (method, d), pf is nan without failures
    """
    if methods is None:
        methods = [None] * len(probabilities)

    points = {}
    for p, d, f, n, m in zip(probabilities, distances, failures, runs, methods):
        key = d if m is None else (m, d)
        points.setdefault(key, []).append((p, f, n))

    data = {}
    for key, pts in sorted(points.items(), key=lambda kv: kv[0]):
        curve = {"x": [], "y": [], "yerr_minus": [], "yerr_plus": []}
        for p, f, n in sorted(pts):
            fit = sinter.fit_binomial(num_shots=n, num_hits=f, max_likelihood_factor=max_likelihood_factor)
            best = fit.best if f != 0 else float("nan")
            curve["x"].append(p)
            curve["y"].append(best)
            curve["yerr_minus"].append(best - fit.low)
            curve["yerr_plus"].append(fit.high - best)
        data[key] = curve

    return data


def threshold_plot_scan(probabilities: list[float], distances: list[int], failures: list[float], runs: list[int], title: str):
    """
    The scan plot of the failure rate over the error probability, one curve per distance, on logarithmic axes.

    PARAMETERS
        probabilities (list[float]): error probabilities, shape (n,)
        distances (list[int]): distances, shape (n,), every (probability, distance) at most once
        failures (list[float]): numbers of logical failures, shape (n,)
        runs (list[int]): numbers of runs, shape (n,)
        title (str): title of the plot
    RETURN
        fig (matplotlib.figure.Figure): figure
        data (dict): curves of the plot, see scan_data, keys are d
    """
    try: 
        plt.rcParams.update({
            "text.usetex": True,
            "font.family": "serif",  # matches LaTeX's default (Computer Modern)
            "text.latex.preamble": r"""
                \usepackage{amsmath}
                \usepackage{amssymb}
                \usepackage{bm}
                \usepackage{braket}
                \usepackage{esvect}
                \usepackage{xcolor}
                \input{/Users/etiennestock/research/decodingequivalences/thesis/general/notation.tex}
            """,
        })
    except:
        plt.rcParams.update({
            "text.usetex": False,  # matplotlib's own mathtext -- no system LaTeX install required
        })

    fig, ax0 = plt.subplots()

    stats = [
        sinter.TaskStats(
            strong_id=f"d{d}_p{p}",
            decoder="decoder",
            json_metadata={"p": p, "d": d},
            shots=n,
            errors=f,
        ) for p, d, f, n in zip(probabilities, distances, failures, runs)
    ]

    def group_func(stat):
        """
        Groups the points by distance for sinter, labelled $d = {d}$.
        """
        d = stat.json_metadata["d"]
        label = rf"$d = {d}$"
        return {"label": label, "sort": d}

    def x_func(stat):
        """
        The error probability of a point as x value for sinter.
        """
        return stat.json_metadata["p"]

    sinter.plot_error_rate(
        ax=ax0,
        stats=stats,
        x_func=x_func,
        group_func=group_func,
    )

    ax0.set_title(title)
    ax0.set_xlabel(r"$p$")
    ax0.set_ylabel(r"$p_f$")
    ax0.set_yscale('log')
    ax0.set_xscale('log')
    ax0.legend()

    return fig, scan_data(probabilities, distances, failures, runs)


def threshold_plot_detail(probabilities: list[float], distances: list[int], failures: list[float], runs: list[int], title: str):
    """
    Threshold plot with two panels, the data zoomed in around the threshold and the collapsed plot over
    x = (p - pT) d^(1/nu) with the fitted curve, see fit_curves.

    PARAMETERS
        probabilities (list[float]): error probabilities, shape (n,)
        distances (list[int]): distances, shape (n,), every (probability, distance) at most once
        failures (list[float]): numbers of logical failures, shape (n,)
        runs (list[int]): numbers of runs, shape (n,)
        title (str): title of the plot
    RETURN
        fig (matplotlib.figure.Figure): figure
        data (dict): {"curves": scan_data of the left panel, "collapse": {"curves": {d: {"x", "y"}}, "fit": {"x", "y"},
            "params": {name: (value, error)} for A, B, C, pT, nu}}
    """
    try: 
        plt.rcParams.update({
            "text.usetex": True,
            "font.family": "serif",  # matches LaTeX's default (Computer Modern)
            "text.latex.preamble": r"""
                \usepackage{amsmath}
                \usepackage{amssymb}
                \usepackage{bm}
                \usepackage{braket}
                \usepackage{esvect}
                \usepackage{xcolor}
                \input{/Users/etiennestock/research/decodingequivalences/thesis/general/notation.tex}
            """,
        })
    except:
        plt.rcParams.update({
            "text.usetex": False,  # matplotlib's own mathtext -- no system LaTeX install required
        })

    fig, axes = plt.subplots(
        1, 2,
        figsize=(6.4 * 2, 4.8),
        gridspec_kw={'wspace': 0.4}, 
        sharey=False, squeeze=False,
    )
    ax0 = axes[0][0]
    ax1 = axes[0][1]

    failureRate = [f/n for f, n in zip(failures, runs)]
    _, popt, pcov = fit_curves(probabilities, distances, failures, runs)

    A, Aerr = popt[0], math.sqrt(pcov[0,0])
    B, Berr = popt[1], math.sqrt(pcov[1, 1])
    C, Cerr = popt[2], math.sqrt(pcov[2, 2])
    pT, pTerr = popt[-2], math.sqrt(pcov[-2,-2])
    nu, nuerr = popt[-1], math.sqrt(pcov[-1,-1])
    label = (
        rf"$A + Bx + Cx^2$" + "\n" +
        rf"$A = {format(A, Aerr)}$" + "\n" +
        rf"$B = {format(B, Berr)}$" + "\n" +
        rf"$C = {format(C, Cerr)}$" + "\n" +
        rf"$p_t = {format(pT, pTerr)}$" + "\n" +
        rf"$\nu = {format(nu, nuerr)}$"
    )

    x = [(p - pT) * d**(1/nu) for p, d in zip(probabilities, distances)]
    xVar = np.linspace(min(x), max(x), 100)
    ax1.plot(xVar, A + B*xVar + C*xVar**2, label=label, color='black')

    distancesUnique = list(set(distances))
    for d in distancesUnique:
        xMasked, fRateMasked = [], []
        for i, distance in enumerate(distances): 
            if d == distance: 
                xMasked.append(x[i])
                fRateMasked.append(failureRate[i])

        ax1.plot(xMasked, fRateMasked, linestyle='None', marker='.', label=f"d = {d}")

    ax1.set_title("Collapsed plot")
    ax1.set_xlabel(r"$(p - p_t)^{1/\nu}$")
    ax1.set_ylabel(r"$p_f$")
    ax1.legend()

    stats = [
        sinter.TaskStats(
            strong_id=f"d{d}_p{p}",
            decoder="decoder",
            json_metadata={"p": p, "d": d},
            shots=n,
            errors=f,
        ) for p, d, f, n in zip(probabilities, distances, failures, runs)
    ]

    def group_func(stat):
        """
        Groups the points by distance for sinter, labelled $d = {d}$.
        """
        d = stat.json_metadata["d"]
        label = rf"$d = {d}$"
        return {"label": label, "sort": d}

    def x_func(stat):
        """
        The error probability of a point as x value for sinter.
        """
        return stat.json_metadata["p"]

    sinter.plot_error_rate(
        ax=ax0,
        stats=stats,
        x_func=x_func,
        group_func=group_func,
    )

    ax0.set_title("Landscape plot")
    ax0.set_xlabel(r"$p$")
    ax0.set_ylabel(r"$p_f$")
    ax0.legend()

    # ax0.set_yscale('log')
    # ax0.set_xscale('log')

    fig.suptitle(title)

    data = {
        "curves": scan_data(probabilities, distances, failures, runs),
        "collapse": {
            "curves": {
                d: {
                    "x": [xi for xi, di in zip(x, distances) if di == d],
                    "y": [fi for fi, di in zip(failureRate, distances) if di == d],
                } for d in sorted(distancesUnique)
            },
            "fit": {"x": xVar.tolist(), "y": (A + B*xVar + C*xVar**2).tolist()},
            "params": {
                name: (float(value), float(err)) for name, value, err in
                zip(["A", "B", "C", "pT", "nu"], [A, B, C, pT, nu], [Aerr, Berr, Cerr, pTerr, nuerr])
            },
        },
    }

    return fig, data


def absolute_value_scan(probabilities: list[float], distances: list[int], methods: list[str], failures: list[float], runs: list[int], title: str):
    """
    Scan plot comparing the failure rates of several methods, one curve per method and distance, on logarithmic axes.

    PARAMETERS
        probabilities (list[float]): error probabilities, shape (n,)
        distances (list[int]): distances, shape (n,)
        methods (list[str]): method of each point, shape (n,)
        failures (list[float]): numbers of logical failures, shape (n,)
        runs (list[int]): numbers of runs, shape (n,)
        title (str): title of the plot
    RETURN
        fig (matplotlib.figure.Figure): figure
        data (dict): curves of the plot, see scan_data, keys are (method, d)
    """
    try: 
        plt.rcParams.update({
            "text.usetex": True,
            "font.family": "serif",  # matches LaTeX's default (Computer Modern)
            "text.latex.preamble": r"""
                \usepackage{amsmath}
                \usepackage{amssymb}
                \usepackage{bm}
                \usepackage{braket}
                \usepackage{esvect}
                \usepackage{xcolor}
                \input{/Users/etiennestock/research/decodingequivalences/thesis/general/notation.tex}
            """,
        })
    except:
        plt.rcParams.update({
            "text.usetex": False,  # matplotlib's own mathtext -- no system LaTeX install required
        })

    fig, ax0 = plt.subplots()

    stats = [
        sinter.TaskStats(
            strong_id=f"{m}_d{d}_p{p}",
            decoder=m,
            json_metadata={"p": p, "d": d, "method": m},
            shots=n,
            errors=f,
        ) for p, d, f, n, m in zip(probabilities, distances, failures, runs, methods)
    ]

    def group_func(stat):
        """
        Groups the points by method and distance for sinter.
        """
        d = stat.json_metadata["d"]
        m = stat.json_metadata["method"]
        label = rf"{m}, $d = {d}$"
        return {"label": label, "sort": (m, d)}

    def x_func(stat):
        """
        The error probability of a point as x value for sinter.
        """
        return stat.json_metadata["p"]

    sinter.plot_error_rate(
        ax=ax0,
        stats=stats,
        x_func=x_func,
        group_func=group_func,
    )

    ax0.set_title(title)
    ax0.set_xlabel(r"$p$")
    ax0.set_ylabel(r"$p_f$")
    ax0.set_yscale('log')
    ax0.set_xscale('log')
    ax0.legend()

    return fig, scan_data(probabilities, distances, failures, runs, methods)
