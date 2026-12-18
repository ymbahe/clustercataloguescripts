from astropy.table import Table
import h5py as h5
import numpy as np
import copy

bit = 'S1-10p2'

data_dir = '/Users/ybahe/Projects/ClusterCatalogues/DATA/SDSS'
seedvalue_file = f'{data_dir}/{bit}-SeedValues-Corrected.hdf5'

re_file = f'{data_dir}/{bit}-ReEvaluate2398.dat'
re_seedvalue_file = f'{data_dir}/SeedValues_{bit}-O26-RE2398.hdf5.RE.0'

seedvalue_output_file = f'{data_dir}/{bit}-SeedValues-Corrected.hdf5'

def load_hdf5(file_name):
    data = {}
    with h5.File(file_name, 'r') as f:
        for key in f:
            data[key] = f[key][...]
    return data

sv_orig = load_hdf5(seedvalue_file)
sv_out = copy.deepcopy(sv_orig)

update_sv = True

try:
    re_data = Table.read(re_file, format='ascii')
    sv_re = load_hdf5(re_seedvalue_file)
except IndexError:
    print("No data found in re-evaluation file!")
    update_sv = False

if update_sv:
    print("Incorporating corrected values...")
    for ii in range(len(re_data)):
        iseed = re_data['SeedIndex'][ii]
        if re_data['Exclude'][ii] == 1:
            print(f"      EXCLUDING #{ii} (S{iseed})!")
            sv_out['LogMass50'][iseed] = -1
        if re_data['Override'][ii] == 0:
            print(f"   Not updating #{ii} (S{iseed})")
            continue
        print(f"   Updating #{ii} (S{iseed})")
        for key in sv_re:
            if key in ['WeightEdges']: continue
            sv_out[key][iseed] = sv_re[key][iseed]
            
# Write output
with h5.File(seedvalue_output_file, 'w') as o:
    for key in sv_out:
        o[key] = sv_out[key]

