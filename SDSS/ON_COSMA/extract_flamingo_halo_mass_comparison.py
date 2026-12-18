import numpy as np
import h5py as h5

from pdb import set_trace

#soap_file = '/cosma8/data/dp004/flamingo/Runs/L2800N5040/HYDRO_FIDUCIAL/SOAP-HBT/halo_properties_0078.hdf5'
soap_file = '/cosma8/data/dp004/flamingo/Runs/L1000N3600/HYDRO_FIDUCIAL/SOAP-HBT/halo_properties_0078.hdf5'

print(f"Reading data...")
with h5.File(soap_file, 'r') as f:
    print(f"M200c...")
    m200c = f['SO/200_crit/TotalMass'][...] * 1e10
    c200c = f['SO/200_crit/Concentration'][...]
    print(f"CenFlag...")
    cenflag = f['InputHalos/IsCentral'][...]
    print(f"M200m...")
    m200m = f['SO/200_mean/TotalMass'][...] * 1e10
    print(f"M500c...")
    m500c = f['SO/500_crit/TotalMass'][...] * 1e10
    print(f"MFOF...")
    mfof = f['InputHalos/FOF/Masses'][...] * 1e10
    
ind_cl = np.nonzero((mfof > 3e11) & (cenflag == 1))[0]
print(f"There are {len(ind_cl)} groups")

with h5.File('/cosma8/data/dp004/dc-bahe1/COLIBRE/FlamingoMassComparison_L1m8_z0_wFOF.hdf5', 'w') as o:
    o['M200c'] = m200c[ind_cl]
    o['C200c'] = c200c[ind_cl]
    o['M200m'] = m200m[ind_cl]
    o['M500c'] = m500c[ind_cl]
    o['MFOF'] = mfof[ind_cl]
