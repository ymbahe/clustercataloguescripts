import numpy as np

def find_indices(pm, value):
    """Quick retrieval of indices matching a given value."""
    array = pm['Idx1']
    sorter = pm['Sorter1']
    ind_low = np.searchsorted(array, value, sorter=sorter, side='left')
    ind_high = np.searchsorted(array, value, sorter=sorter, side='right')
    return sorter[ind_low:ind_high]


def find_median(p, perc=0.5):
    """Find the median of a differential distribution"""
    p_cum = np.cumsum(p)
    p_cum /= p_cum[-1]

    n_p = len(p)
    xedges = np.linspace(0, 1, num=n_p + 1)
    x = (xedges[1:] + xedges[:-1]) / 2
    
    ind_high = np.searchsorted(p_cum, perc, side='left')
    ind = ind_high - 1
    fac = (
        (p_cum[ind_high] - 0.5)
        / (p_cum[ind_high] - p_cum[ind]) * (x[ind_high] - x[ind])
    )
    return x[ind_high] - fac


def get_p_posterior(n, k, prior):
    """Get the PPF for a sample of n with k successes and a given prior."""

    n_p = len(prior)
    pedges = np.linspace(0, 1, num=n_p + 1)
    p = (pedges[1:] + pedges[:-1]) / 2

    log_p_post = np.zeros(n_p)
    for ip in range(n_p):
        p_curr = p[ip]  
        log_likelihood = k * np.log10(p_curr) + (n-k) * np.log10(1 - p_curr)
        log_prior = np.log10(prior[ip])
        log_p_post[ip] = (log_likelihood + log_prior)

    bias = np.max(log_p_post)
    log_p_post -= bias
    p_post = 10.0**(log_p_post)

    p_tot = np.sum(p_post)
    p_post /= (p_tot * 1/len(prior))
    
    return p_post


def load_hdf5(file_name):
    data = {}
    with h5.File(file_name, 'r') as f:
        for key in f:
            data[key] = f[key][...]
    return data