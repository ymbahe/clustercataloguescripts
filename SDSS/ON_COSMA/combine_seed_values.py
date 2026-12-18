import numpy as np
import h5py as h5

n_in = 84

#data_dir = '/cosma8/data/dp004/dc-bahe1/COLIBRE/FlamingoTestData'
data_dir = '/cosma7/data/dp004/dc-bahe1/SDSS'
#data_dir = '/cosma7/data/dp004/dc-bahe1/GAMA'
#data_dir = '/cosma7/data/dp004/dc-bahe1/SDSS/FlamingoTestData'
#data_dir = '/cosma8/data/dp004/dc-bahe1/COLIBRE/EAGLE/EagleTestData'
#data_dir = '/cosma8/data/dp004/dc-bahe1/COLIBRE/GAMA'
#data_dir = '/cosma8/data/dp004/dc-bahe1/COLIBRE/SDSS'

#in_root = 'SeedResults_L1m8_ML9p4-Msmin10p6_100p_N1e5B_J26.hdf5'
#in_root = 'SeedResults_L1m8_ML9p0-Msmin10p5-C11p5_100p_N1e5B_J26.hdf5'
in_root = 'S1-10p2-SeedValues.hdf5'
#in_root = 'G1-9p0-SeedValues.hdf5'
#in_root = 'SeedResults_L2p8m9_ML9p7-Msmin10p7_95p_N1e4B_A26.hdf5'
#in_root = 'SeedResults_L2p8m9_ML9p8-Msmin10p7-C12p5_95p_N1e5B_J26.hdf5'
#in_root = 'S1zNoSc-10p2-SeedValues.hdf5'
#in_root = 'SeedResults_L2p8m9zNoSc-MDS0_ML10p2-Msmin11p0-C13p0_95p_N1e5B_J26.hdf5'
#in_root = 'SeedValues_GXH_L1m8-100p-msc0p1_20kpcC_ML9p4.hdf5'
#in_root = 'SeedValues_WBJX_L2p8m9-85p-msc0p1_50kpc.hdf5'
#in_root = 'SeedValues_WBJ_L2p8m9-85p-msc0p1_50kpc.hdf5'
#in_root = 'SeedValues_GXH_L1m8-100p-msc0p1_20kpcC_VSL-NM100-PCLOGM-FIXMSTAR.hdf5'
#in_root = 'SeedValues_WBJZZ-10p2_L2p8m9-90p-msc0p1_50kpc_VSL-NMIN100-PCLOGM-FIXMSTAR.hdf5'
#in_root = 'SeedValues_WBJ3-10p7_L2p8m9-90p-msc0p1_50kpc_VSL-NMIN100-PCLOGM-FIXMSTAR.hdf5'
#in_root = 'SeedValues_WBJ0-10p0_L2p8m9-90p-msc0p1_50kpc_VSL-NMIN100-PCLOGM-FIXMSTAR.hdf5'
#in_root = 'SeedResults_L1m8_ML9p4_ic_N1e4-PCFREESTART.hdf5
#in_root = 'SeedValues_G1_L1m8-100p-msc0p1_ML9p0_Msmin10p4.hdf5'
#in_root = 'SeedResults_L1m8_ML9p4-Msmin10p6_ic_N1e5B-PCLOGMSTART_VSL_NF100_NFP100_FIXMS.hdf5'
#in_root = 'SeedResults_L2p8m9_ML10p7-Msmin11p4_90p_N1e4B_FID26.hdf5'
#in_root = 'SeedResults_L2p8m9_ML10p0-Msmin11p0_90p_N1e4B_FID26.hdf5'
#in_root = 'SeedResults_L2p8m9_N1e4_VSL-NMIN100-PCLOGM.hdf5'
#in_root = 'SeedResults_L1m8_ML9p4_ic_N1e4H-PCLOGMSTART_VSL_NF100_NFP100_FIXMS.hdf5'
#in_root = 'SeedResults_L1m8_ML9p4_ic_N1e4M-PCLOGMSTART_VSL_NF100_NFP100_FIXMS.hdf5'
#in_root = 'SeedValues_GX_L400m7-100p-msc0p1_50kpcC.hdf5'
#in_root = 'SeedResults_EAGLE-L100m6R_ic_ML9p4_VSL_NF100_NFP100_FIXMS.hdf5'
#in_root = 'SeedValues_WBJX_L2p8m9-85p-msc0p1_50kpc.hdf5'
#in_root = 'SeedValues_WBJ_L2p8m9-85p-msc0p1_50kpc_VSL.hdf5'
#in_root = 'SeedValues_WBJ_L2p8m9-90p-msc0p1_50kpc_VSL-NMIN100-PCLOGM-FIXMSTAR.hdf5'

full_output_file = f'{data_dir}/{in_root}'

data = {}
for iifile in range(n_in):
    
    input_file = f'{data_dir}/{in_root}.{iifile}'
    with h5.File(input_file, 'r') as f:
        ind_use = np.nonzero(f['LogMass50'][...] > 0)[0]
        for key in f:
            if iifile == 0:
                data[key] = f[key][...]
                continue
            else:

                if key in ['WeightEdges']:
                    continue
                
                tdata = f[key][...]
                data[key][ind_use, ...] = tdata[ind_use, ...]

print(np.count_nonzero(data['LogMass50'] == 0))
                
with h5.File(full_output_file, 'w') as o:
    for key in data:
        o[key] = data[key]
            
                
                
                


