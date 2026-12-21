"""Replay frozen parameters, with causal filtering explicitly separate from smoothing."""
import numpy as np
import pandas as pd
from scipy.stats import norm

from .data import FEATURES, KEY, batch, need
from .model import pack, unpack


def load_model(out, info, prep):
    """Check the fitted transformation before loading a numerical model."""
    with np.load(out/info["path"], allow_pickle=False) as a:
        need(list(a["features"]) == FEATURES, "Unexpected feature order")
        for col, ref in (("imputation",prep[0].statistics_), ("center",prep[-1].mean_),
                         ("scale",prep[-1].scale_)):
            need(np.allclose(a[col],ref,atol=1e-10,rtol=1e-10), "Preprocessing mismatch")
        m, order = unpack(a), a["state_order"]
        need(m.n_components == info["k"] and m.covariance_type == info["covariance"],
             "Mismatch with manifest")
        need(np.array_equal(order,np.argsort(m.means_[:,0],kind="stable")), "Invalid state order")
    return m, order


def memoryless(model, train):
    """Ablate temporal dependence using training posterior frequencies, keeping emissions."""
    marginal = model.score_samples(train.X, lengths=train.lengths)[1].mean(axis=0)
    arrays = pack(model)
    arrays["start"] = marginal
    arrays["transition"] = np.tile(marginal, (model.n_components, 1))
    return unpack(arrays)


def filter_forward(model, sequences):
    """Compute P(z_t | x_0:t) and log p(x_t | x_0:t-1), restarting at every fire."""
    X, lengths = sequences.X, sequences.lengths
    need(lengths.sum()==len(X) and np.all(lengths>0), "Invalid sequence lengths")
    log_emission = model._compute_log_likelihood(X)
    alpha = np.empty_like(log_emission)
    logp = np.empty(len(X))
    with np.errstate(divide="ignore"):
        log_initial = np.log(model.startprob_)
        log_A = np.log(model.transmat_)
        for start, length in zip(sequences.starts, lengths):
            log_prior = log_initial
            for i in range(start, start+length):
                joint = log_prior + log_emission[i]
                logp[i] = np.logaddexp.reduce(joint)
                log_alpha = joint - logp[i]
                alpha[i] = np.exp(log_alpha)
                log_prior = np.logaddexp.reduce(log_alpha[:,None] + log_A, axis=0)
    need(np.isfinite(logp).all() and np.allclose(alpha.sum(axis=1),1), "Bad forward pass")
    return alpha, logp


def next_risk(model, filtered, prep, cut):
    """Marginal Gaussian upper-tail mixture for area at time t+1, given x through t."""
    j = FEATURES.index("area")
    z_cut = (np.log1p(cut) - prep[-1].mean_[j]) / prep[-1].scale_[j]
    mu, sd = model.means_[:,j], np.sqrt(model.covars_[:,j,j])
    tail = norm.sf((z_cut-mu)/sd)
    risk = (filtered @ model.transmat_) @ tail
    need(np.isfinite(risk).all() and risk.min()>=-1e-12 and risk.max()<=1+1e-12,"Invalid probability")
    return np.clip(risk,0,1)


def sequence_frame(data, part, model, order, seq):
    """Output retrospective labels and separate forward estimates. Never inputs to fit."""
    filtered, contribution = filter_forward(model,seq)
    ll, smoothed = model.score_samples(seq.X, lengths=seq.lengths)
    need(abs(ll - contribution.sum()) < 1e-6, "Forward and model LL disagree")
    path = model.predict(seq.X, lengths=seq.lengths)
    state_names = np.array([f"S{j+1:02d}" for j in range(len(order))])
    original_to_ranked = np.argsort(order)
    pf, ps = filtered[:,order], smoothed[:,order]
    rows = data[KEY+["step_start_utc","step_end_utc","provisional","method"]].copy()
    rows["partition"] = part
    rows["state_viterbi"] = state_names[original_to_ranked[path]]
    rows["state_filtered"] = state_names[np.argmax(pf,axis=1)]
    rows["p_max_filtered"] = pf.max(axis=1)
    rows["p_max_smoothed"] = ps.max(axis=1)
    rows["ll_increment"] = contribution
    for j,name in enumerate(state_names):
        rows[f"filtered_{name}"] = pf[:,j]
        rows[f"smoothed_{name}"] = ps[:,j]
    return rows, filtered

