"""Construct a test seed file, from FLAMINGO/EAGLE library."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import h5py as h5

from astropy.cosmology import LambdaCDM
from astropy.cosmology import Planck18
from astropy.table import Table

from pdb import set_trace

import copy

import sophia.haloes

#data_dir = '/cosma8/data/dp004/dc-bahe1/COLIBRE/'
data_dir = '/cosma7/data/dp004/dc-bahe1/SDSS/'
snap_dir = '/snap7/scratch/dp004/dc-bahe1/FlamingoObsData/'

#out_dir = f'{data_dir}/EAGLE/EagleTestData/'
out_dir = f'{data_dir}/FlamingoTestData/'

#lib_file = f'{data_dir}/FlamingoObsData/FlamingoObsData_L2p8m9_90p-msc0p1_S78_50kpc_unified_inclusive_ML10p7_Msmin11p3.hdf5'
lib_file = f'{data_dir}/FlamingoObsData/FlamingoObsDataMultitier_L2p8m9z_msc0p0_S77_50kpc_inclusive_ML10p2-Msmin10p9_J26.hdf5'
#lib_file = f'{data_dir}/FlamingoObsData/FlamingoObsDataMultitier_L1m8_msc0p1_S76_20kpcC_inclusive_ML9p4-Msmin10p5_J26.hdf5'
#xlib_file = f'{snap_dir}/FlamingoObsDataExtra_L1m8_100p-msc0p1_S76_20kpcC_inclusive_ML9p4-Msmin10p5_J26.hdf5'
xlib_file = None

#lib_file = f'{data_dir}/FlamingoObsData/FlamingoObsData_L2p8m9_90p-msc0p1_S78_50kpc_unified_inclusive_ML10p0_Msmin11p1.hdf5'
#out_file = 'EvalSeedFeatures_L2p8m9_90p-msc0p1_S78_50kpc_ic_N1e4.dat'
out_file = 'EvalSeedFeatures_L2p8m9_95p-msc0p0_S77_50kpc_ic_N1e5B-CenOnly13p0_ML10p2-Msmin11p0_J26.dat'
#out_file = 'EvalSeedFeatures_L1m8_100p-msc0p1_S76_20kpcC_ic_N1e5B-CenOnly11p5_ML9p4-Msmin10p6_J26.dat'
#out_file = 'EvalSeedFeatures_L1m8_100p-msc0p1_S76_20kpcC_ic_N1e5B_ML9p4-Msmin10p6_J26.dat'

#lib_file = f'{data_dir}/FlamingoObsData/FlamingoObsData_L1m8_100p-msc0p1_S78_20kpcC_unified_inclusive_ML9p4_Msmin10p5.hdf5'
#lib_file = f'{data_dir}/FlamingoObsData/FlamingoObsData_L1m8_100p-msc0p1_S78_20kpcC_unified_inclusive_ML9p7_Msmin10p5.hdf5'
#out_file = 'EvalSeedFeatures_L1m8_100p-msc0p1_S78_20kpcC_ic_N1e5B_ML9p4-Msmin10p6.dat'
#out_file = 'EvalSeedFeatures_L1m8_100p-msc0p0_S78_20kpcC_ic.dat'

#lib_file = f'{data_dir}/EAGLE/EagleObsData_L100m6_100p-msc0p1_S28_30kpc_unified_inclusive_ML9p4.hdf5'
#out_file = 'EvalSeedFeatures_L100m6R_100p-msc0p1_S28_30kpc_ic_Mstar10p2-all_ML9p4.dat'

mseed_min = 11.0
mhalo_min = 13.0
fcompl_target = 0.95
n_samples = 100000
rng_seed = 2205 # 42 for 'A', 2205 for 'B'

# Read previously computed library catalogue
fdata = {}

with h5.File(lib_file, 'r') as f:
    # First case for 'separate-completeness' files:
    if 'NGal' in f:
        for key in f:
            fdata[key] = f[key][...]
        is_multitier = False
            
    # Second case for multi-tier files:
    elif 'CompletenessFractions' in f:
        fcompl = f['CompletenessFractions'][...]
        itier = np.argmin(np.abs(fcompl - fcompl_target))
        print(f"Using tier {itier} [{fcompl[itier]:.3f}]")
        
        for key in f:
            if key in ['Sorters', 'CompletenessFractions']: continue
            print(f"Reading {key}...")
            if key in ['CenFlag', 'LogM200', 'LogMstar50kpc']:
                if key in f:
                    fdata[key] = f[key][...]
            else:
                fdata[key] = f[key][:, itier]
        is_multitier = True
                
    else:
        print(f"Unexpected input library format!")
        set_trace()

xdata = {}
if xlib_file is not None:
    with h5.File(xlib_file, 'r') as f:
        for key in f:
            xdata[key] = f[key][...]
            
# Generate labels and features
if is_multitier:
    lib_logmass = fdata['LogM200']
    lib_cenflag = fdata['CenFlag']
    if 'LogMstar50kpc' in fdata:
        lib_logmstar50 = fdata['LogMstar50kpc']
    else:
        lib_logmstar50 = None
    lib_features = copy.deepcopy(fdata)
    for key in ['LogM200', 'CenFlag', 'LogMstar50kpc']:
        if key in lib_features:
            del(lib_features[key])
    lib_features_mass = copy.deepcopy(lib_features)
    for key in [
        'dprojmmlow', 'dprojmmmid', 'dprojmmhigh',
        'dprojapmaxcen', 'dprojapmax', 'dprojapmaxwide',
        'dprojapmaxxwide', 'dvzapmaxcen', 'dvzapmax', 'dvzapmaxwide',
        'dvzapmaxxwide', 'logmapmaxcen', 'logmapmax', 'logmapmaxwide',
        'logmapmaxxwide', 'dprojcomcen', 'dprojcom', 'dprojcomwide',
        'dprojcomxwide'
    ]:
        print(f"Removing {key} from lib_features_mass...")
        del(lib_features_mass[key])

        
else:
    lib_logmass = np.log10(fdata['M200'])
    lib_cenflag = fdata['CenFlag']
    lib_features = sophia.haloes.features_from_data(fdata, ftype='censat')
    lib_features_mass = sophia.haloes.features_from_data(fdata, ftype='mass')

lib_logmstar50 = lib_soapindex = lib_mstartrue = None
if 'LogMstar50kpc' in xdata:
    lib_logmstar50 = xdata['LogMstar50kpc']
if 'SOAPIndex' in xdata:
    lib_soapindex = xdata['SOAPIndex']
if 'LogMstarTrue' in xdata:
    lib_mstartrue = xdata['LogMstarTrue']
    
# Select random sample of test seeds
rng = np.random.default_rng(rng_seed)  # 42 for A

# TEMPORARY CHANGE for EAGLE: Should be 10.5
#ind_mstar = np.nonzero((lib_features['logm'] > 10.5) & (lib_cenflag <= 1))[0]

# THIS FOR 2p8_m9:
ind_mstar = np.nonzero((lib_features['logm'] > mseed_min) & (lib_cenflag <= 1) & (lib_logmass > mhalo_min))[0]
# THIS FOR 1_m8:
#ind_mstar = np.nonzero((lib_features['logm'] > 10.6) & (lib_cenflag <= 1))[0]

#ind_sel_mstar = ind_mstar
size = min(n_samples, len(ind_mstar))
print(f"Selecting {size} / {len(ind_mstar)} seeds for testing.")
ind_sel_mstar = rng.choice(ind_mstar, size=size, replace=False)

#ind_mhalo = np.nonzero(
#    (lib_cenflag == 1)
#    & (lib_logmass >= 13.0)
#    & (~np.isin(np.arange(len(lib_cenflag)), ind_sel_mstar))
#)[0]
#ind_sel_mhalo = rng.choice(ind_mhalo, size=500, replace=False)

#ind_sel = np.concatenate((ind_sel_mstar, ind_sel_mhalo))
ind_sel = ind_sel_mstar #np.concatenate((ind_sel_mstar, ind_sel_mhalo))

# Optionally shuffle the seeds, to blind their order
# (only really needed when doing visual classification)
#rng.shuffle(ind_sel)

ft_tab = Table()
for key in lib_features:
    ft_tab[key] = lib_features[key][ind_sel]

ft_mtab = Table()
for key in lib_features_mass:
    ft_mtab[key] = lib_features_mass[key][ind_sel]

true_values = Table()
true_values['CenFlag'] = lib_cenflag[ind_sel]
true_values['M200'] = lib_logmass[ind_sel]
#true_values['SeedIndex'] = ind_sel #fdata['SeedIndex'][ind_sel]
true_values['SelectionIndex'] = ind_sel
#true_values['D2D'] = fdata['D2D'][ind_sel]
#true_values['D3D'] = fdata['D3D'][ind_sel]
true_values['CompletenessFraction_250kpc'] = fcompl_target
true_values['CompletenessFraction_500kpc'] = fcompl_target
true_values['CompletenessFraction_1Mpc'] = fcompl_target
true_values['CompletenessFraction_2Mpc'] = fcompl_target

if lib_soapindex is not None:
    true_values['SOAPIndex'] = lib_soapindex[ind_sel]
if lib_logmstar50 is not None:
    true_values['LogMstar50kpc'] = lib_logmstar50[ind_sel]
if lib_mstartrue is not None:
    true_values['LogMstarTrue'] = lib_mstartrue[ind_sel]
    
ft_tab.write(f'{out_dir}/{out_file}.censat', format='ascii', overwrite=True)
ft_mtab.write(f'{out_dir}/{out_file}.mass', format='ascii', overwrite=True)
true_values.write(f'{out_dir}/{out_file}.labels', format='ascii', overwrite=True)

