"""Gaussian HMM estimator, safeguards and scoring. No I/O or split decisions."""
import logging
import warnings

import numpy as np
from hmmlearn.hmm import GaussianHMM
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from .data import FEATURES, need


class BoundedGaussianHMM(GaussianHMM):
    """Constrained EM. Project each fitted covariance to variance ≥ min_covar.

    The hmmlearn 0.3.3 initialisation floor alone does not enforce a lower
    bound at every M step. This subclass handles all three covariance layouts.
    The unpenalised M step (covars_prior=0) is followed by eigenvalue clipping.
    """
    def _do_mstep(self, stats):
        if not np.all(stats["post"] > 1e-8):
            raise FloatingPointError("Collapsed state")
        super()._do_mstep(stats)
        if self.covariance_type == "diag":
            self._covars_ = np.maximum(self._covars_, self.min_covar)
        else:
            symmetric = (self._covars_ + self._covars_.swapaxes(-1, -2)) / 2
            e, v = np.linalg.eigh(symmetric)
            self._covars_ = (v * np.maximum(e, self.min_covar)[..., None, :]) @ v.swapaxes(-1, -2)


def parameters(k, cov, d=len(FEATURES)):
    free_cov = {"tied": d * (d+1)//2, "diag": k*d, "full": k*d*(d+1)//2}
    return (k-1) + k*(k-1) + k*d + free_cov[cov]


def build(k, cov, seed, n, *, floor=0.04, cap=240, tol_per_step=1e-5):
    return BoundedGaussianHMM(
        n_components=int(k), covariance_type=cov, random_state=int(seed),
        n_iter=cap, tol=tol_per_step*n, implementation="scaling",
        covars_prior=0.0, min_covar=floor,
    )


def fit_model(train, k, cov, seed, **options):
    """Independent restarts. Fall back to log recursions if scaled EM underflows."""
    model = build(k, cov, seed, len(train.X), **options)
    try:
        model.fit(train.X, lengths=train.lengths)
    except ValueError as exc:
        if "underflow" not in str(exc).lower():
            raise
        model = build(k, cov, seed, len(train.X), **options)
        model.implementation = "log"
        model.fit(train.X, lengths=train.lengths)
    # Rescore final parameters, including the last M step, in the log domain.
    engine = model.implementation
    model.implementation = "log"
    return model, engine


def diagnostics(model, train, *, tuned=True):
    ll, gamma = model.score_samples(train.X, lengths=train.lengths)
    history = np.r_[list(model.monitor_.history), ll]
    increments = np.diff(history) / len(train.X)
    eigs = np.linalg.eigvalsh(model.covars_)
    support = np.add.reduceat(gamma, train.starts, axis=0)
    model._check()
    need(np.isfinite(history).all() and np.isfinite(gamma).all() and eigs.min() > 0,
         "Non-finite solution or invalid covariance")
    tol = model.tol / len(train.X)
    # A monitor can stop at the cap or after a decrease. Require two small gains.
    stable = (len(increments) >= 2 and np.min(increments) >= -1e-7
              and np.max(np.abs(increments[-2:])) <= tol * 1.05)
    mass = support.sum(axis=0)
    min_fires = int((support >= 0.5).sum(axis=0).min())
    supported = mass.min() >= max(len(FEATURES)+1, 0.005 * len(train.X)) and min_fires >= 2
    d = parameters(model.n_components, model.covariance_type)
    if tuned:
        need(eigs.min() >= model.min_covar - 1e-8, "Variance bound failed")
    return dict(
        train_ll=float(ll), train_step=float(ll/len(train.X)),
        aic=float(2*d-2*ll), bic=float(d*np.log(len(train.X))-2*ll),
        iterations=model.monitor_.iter, reached_cap=bool(model.monitor_.iter >= model.n_iter),
        final_gain=float(increments[-1]), min_gain=float(increments.min()),
        converged=bool(stable), supported=bool(supported),
        min_mass=float(mass.min()), min_mass_pct=float(mass.min()/len(train.X)*100),
        min_fires=min_fires, min_variance=float(eigs.min()),
        max_condition=float((eigs[:, -1]/eigs[:, 0]).max()),
        floor_fraction=float((eigs <= model.min_covar+1e-8).mean()) if tuned else np.nan,
        eligible=bool(stable and supported),
    )


def per_fire(model, batch):
    return np.array([model.score(batch.X[i:i+n], lengths=[n])
                     for i, n in zip(batch.starts, batch.lengths)])


class Capture(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def run_restart(train, valid, k, cov, seed, **options):
    """Score every attempted run. Eligibility and restart choice use training only."""
    row = dict(k=k, covariance=cov, seed=seed, parameters=parameters(k, cov),
               converged=False, supported=False, eligible=False, error="")
    handler = Capture()
    logger = logging.getLogger("hmmlearn.base")
    logger.addHandler(handler)
    model = None
    try:
        with warnings.catch_warnings(record=True) as ws, threadpool_limits(limits=1):
            warnings.simplefilter("always")
            model, row["engine"] = fit_model(train, k, cov, seed, **options)
            row.update(diagnostics(model, train))
            if valid is not None:
                ll = model.score(valid.X, lengths=valid.lengths)
                need(np.isfinite(ll), "Invalid validation likelihood")
                row.update(val_ll=ll, val_step=ll / len(valid.X))
            handler.messages.extend(str(w.message) for w in ws)
    except (FloatingPointError, ValueError, np.linalg.LinAlgError, OverflowError) as exc:
        row.update(eligible=False, error=f"{type(exc).__name__}: {exc}")
        model = None
    finally:
        logger.removeHandler(handler)
        row["warnings"] = " | ".join(dict.fromkeys(handler.messages))[:400]
    return row, model


def fit_family(train, valid, k, cov, seeds, **options):
    rows, models, paths = [], [], []
    target = valid if valid is not None else train
    for seed in seeds:
        row, model = run_restart(train, valid, k, cov, seed, **options)
        row["picked"] = False
        rows.append(row)
        if row["eligible"]:
            models.append((row, model))
            paths.append(model.predict(target.X, lengths=target.lengths))
    if not models:
        return rows, None, None, np.nan
    chosen, winner = max(models, key=lambda pair: pair[0]["train_ll"])
    chosen["picked"] = True
    likelihoods = per_fire(winner, target)
    need(np.isclose(likelihoods.sum(), chosen["val_ll" if valid is not None else "train_ll"],
                    atol=1e-5, rtol=1e-9), "Sequence sum disagrees with the joint score")
    ari = [adjusted_rand_score(a, b) for i, a in enumerate(paths) for b in paths[i+1:]]
    return rows, winner, likelihoods, float(np.median(ari)) if ari else np.nan


def pack(model):
    """Return plain numeric arrays in native state order, without executable objects."""
    return dict(start=model.startprob_, transition=model.transmat_, means=model.means_,
                covariance=model._covars_, covariance_type=np.array(model.covariance_type))


def unpack(arrays):
    model = GaussianHMM(n_components=len(arrays["start"]),
                        covariance_type=str(arrays["covariance_type"].item()),
                        init_params="", params="", implementation="log")
    model.startprob_ = arrays["start"]
    model.transmat_ = arrays["transition"]
    model.means_ = arrays["means"]
    model.n_features = arrays["means"].shape[1]
    model.covars_ = arrays["covariance"]
    model._check()
    return model
