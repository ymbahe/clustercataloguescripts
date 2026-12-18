"""Combine the library files at different completeness levels."""

import numpy as np
import sophia.haloes
import h5py as h5
from pdb import set_trace

f_compls = np.array([100, 95, 90, 85, 80, 75, 70, 65, 60])
#f_compls = np.array([100])
n_tiers = len(f_compls)

lib_logmass = None
lib_cenflag = None

targettypes = {
    'logm': np.float32,
    'velmean': np.float32,
    'velmeancen': np.float32,
    'velmeanwide': np.float32,
    'velmeanxwide': np.float32,
    'logmapcen': np.float32,
    'logmap': np.float32,
    'logmapwide': np.float32,
    'logmapxwide': np.float32,
    'veldispcen': np.float32,
    'veldisp': np.float32,
    'veldispwide': np.float32,
    'veldispxwide': np.float32,
    'ngal': np.int16,
    'ngalcen': np.int16,
    'ngalwide': np.int16,
    'ngalxwide': np.int16,
    'massgap': np.float32,
    'massgapcen': np.float32,
    'massgapwide': np.float32,
    'massgapxwide': np.float32,
    'dprojmmlow': np.float32,
    'dprojmmmid': np.float32,
    'dprojmmhigh': np.float32,
    'dprojapmaxcen': np.float32,
    'dprojapmax': np.float32,
    'dprojapmaxwide': np.float32,
    'dprojapmaxxwide': np.float32,
    'dvzapmaxcen': np.float32,
    'dvzapmax': np.float32,
    'dvzapmaxwide': np.float32,
    'dvzapmaxxwide': np.float32,
    'logmapmaxcen': np.float32,
    'logmapmax': np.float32,
    'logmapmaxwide': np.float32,
    'logmapmaxxwide': np.float32,
    'dprojcomcen': np.float32,
    'dprojcom': np.float32,
    'dprojcomwide': np.float32,
    'dprojcomxwide': np.float32
}

allfeatures = None
n_seeds = None

output_file = (
    f'/cosma7/data/dp004/dc-bahe1/SDSS/FlamingoObsData/'
    f'FlamingoObsDataMultitier_L1m9Sz_msc0p1_S76_50kpc_inclusive_ML10p2-Msmin10p9_O26.hdf5'
)
#output_file = (
#    f'/cosma7/data/dp004/dc-bahe1/SDSS/FlamingoObsData/'
#    f'FlamingoObsDataMultitier_L1m8_msc0p1_S76_20kpcC_inclusive_ML9p4-Msmin10p5_J26.hdf5'
#)
#output_file = (
#    f'/cosma7/data/dp004/dc-bahe1/SDSS/FlamingoObsData/'
#    f'FlamingoObsDataMultitier_L1m8z_msc0p1_S76_20kpcC_inclusive_ML9p7-Msmin10p6_J26.hdf5'
#)


for icompl, fcompl in enumerate(f_compls):

    library_file = (
        f'/snap7/scratch/dp004/dc-bahe1/FlamingoObsData/'
        f'FlamingoObsData_L1m9Sz_{fcompl}p-msc0p1_S76_50kpc_inclusive_ML10p2-Msmin10p9_J26.hdf5'
        #f'FlamingoObsData_L1m8z_{fcompl}p-msc0p1_S76_20kpcC_inclusive_ML9p7-Msmin10p6_J26.hdf5'
    )

    print(f"Loading {fcompl} layer...")
    
    fdata = {}
    with h5.File(library_file, 'r') as f:
        for key in f:
            fdata[key] = f[key][...]

    print("   ... extracting M200 and CenFlag...")
    lib_logmass_curr = np.log10(fdata['M200']).astype(np.float32)
    lib_cenflag_curr = fdata['CenFlag'].astype(np.int8)

    if n_seeds is None:
        n_seeds = len(lib_logmass_curr)
    else:
        if len(lib_logmass_curr) != n_seeds:
            raise ValueError(len(lib_logmass_curr))
        
    if lib_logmass is None:
        lib_logmass = lib_logmass_curr
    else:
        if np.max(np.abs(lib_logmass - lib_logmass_curr)) > 0.1:
            raise ValueError
    if lib_cenflag is None:
        lib_cenflag = lib_cenflag_curr
    else:
        if np.max(np.abs(lib_cenflag - lib_cenflag_curr)) > 0:
            raise ValueError

    print("   ... computing features...")
    lib_features_curr = sophia.haloes.features_from_data(fdata)

    print(lib_features_curr.keys())
    print(lib_features_curr['ngalxwide'].max())

    print("   ... converting features to final data types...")
    for key in lib_features_curr:
        lib_features_curr[key] = lib_features_curr[key].astype(targettypes[key])
    
    if allfeatures is None:
        print(f"Initializing output feature table...")
        allfeatures = {}
        for key in lib_features_curr:
            allfeatures[key] = np.zeros((n_seeds, n_tiers), dtype=lib_features_curr[key].dtype) - 1

    print(f"   ... filling tier {icompl} of the output feature table... ")
    for key in lib_features_curr:
        allfeatures[key][:, icompl] = lib_features_curr[key]

    print(f"Writing (partial) output...")
    with h5.File(output_file, 'w') as o:
        for key in allfeatures:
            o[key] = allfeatures[key]
        o['CompletenessFractions'] = f_compls/100
        o['CenFlag'] = lib_cenflag_curr
        o['LogM200'] = lib_logmass_curr

# Final part: generate sorters
print(f"Generating sorters...")
sorters = {}
for key in allfeatures:
    print(key)
    sorters[key] = {}
    if key in ['CompletenessFractions']: continue
    for itier in range(n_tiers):
        print(itier)
        sorter = np.argsort(allfeatures[key][:, itier]).astype(np.int32)
        sorters[key][itier] = sorter

print(f"Writing sorters...")
with h5.File(output_file, 'a') as o:
    for key in sorters:
        print(key)
        for itier in range(n_tiers):
            print(itier)
            o[f'Sorters/{key}/{itier}'] = sorters[key][itier]
