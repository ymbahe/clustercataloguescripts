"""Recompute the stellar mass of FLAMINGO galaxies within apertures."""

import numpy as np
import h5py as h5

from pdb import set_trace

sim_dir = '/cosma8/data/dp004/flamingo/Runs/L1000N3600/HYDRO_FIDUCIAL'

isnap = 76
boxsize = 1000.0

soap_file = sim_dir + f'/SOAP-HBT/halo_properties_{isnap:04d}.hdf5'
snap_file = sim_dir + f'/SOAP-HBT/flamingo_{isnap:04d}.hdf5'#f'/cosma8/data/dp004/dc-bahe1/FLAMINGO/L2800N5040/HYDRO_FIDUCIAL/flamingo_{isnap:04d}.hdf5' #sim_dir + f'/snapshots_reduced/flamingo_{isnap:04d}/flamingo_{isnap:04d}.hdf5'

#f'/SOAP-HBT/flamingo_{isnap:04d}.hdf5'   #

output_file = f'/cosma8/data/dp004/dc-bahe1/COLIBRE/Flamingo_Mstar_L1m8_S{isnap}.hdf5'

def periodic_wrapping(q, boxsize):
        return (q + boxsize/2) % boxsize - boxsize/2

print(f"Loading snapshot data from '{snap_file}'...")
with h5.File(snap_file, 'r') as f:

    aexp = f['Header'].attrs['Scale-factor'][0]
    boxsize = f['Header'].attrs['BoxSize'][0] * aexp
    print(f"a = {aexp}, boxsize = {boxsize}")

    print("   Mass...")
    m = f['PartType4/Masses'][...]
    print("   Subhalo index...")
    shi_alt = f['PartType4/HaloCatalogueIndex'][...]
    print("   Coordinates...")
    pos = f['PartType4/Coordinates'][...] * aexp

print(f"Loading SOAP data from '{soap_file}'...")
with h5.File(soap_file, 'r') as f:
    print("Coordinates...")
    halo_pos = f['InputHalos/HaloCentre'][...] * aexp
    print("HBT index...")
    halo_hbt = f['InputHalos/HaloCatalogueIndex'][...]
    
n_haloes = halo_pos.shape[0]
n_pt = len(m)
print(f"There are {n_haloes} haloes and {n_pt} particles.")

print("Finding star paticles within subhaloes...")
ind_in_halo = np.nonzero(shi_alt >= 0)[0]

print("Truncating particle data to subhalo members...")
m = m[ind_in_halo]
shi_alt = shi_alt[ind_in_halo]
pos = pos[ind_in_halo, :]

print(f"After excluding unbound particles there are {len(m)} left.")

print(f"Computing particle SOAP indices (max HBT: {int(np.max(halo_hbt))})")
hbt_to_soap = np.zeros(int(np.max(halo_hbt)) + 1, dtype=int) - 1
hbt_to_soap[halo_hbt] = np.arange(len(halo_hbt)) 
soap_ind = hbt_to_soap[shi_alt]

shi_alt = None

print(f"Computing particle radii...")

print(f"   Halo centres...")
halo_pos_part = halo_pos[soap_ind, :]

halo_pos = None

print(f"   Distances...")
dpos = periodic_wrapping(pos - halo_pos_part, boxsize) 

halo_pos_part = None

print(f"   R3D...")
dr = np.sqrt(dpos[:, 0]**2 + dpos[:, 1]**2 + dpos[:, 2]**2) * 1e3

print(f"   R2D...")
dr_2d = np.sqrt(dpos[:, 0]**2 + dpos[:, 1]**2) * 1e3

dpos = None

ap_list = [10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0]
#ap_list = [40.0, 45.0, 50.0, 55.0, 60.0]

data = {}

for iap in ap_list:

    print(f"Processing {iap} kpc...")

    ind_sel = np.nonzero(dr < iap)[0]
    ind_sel_2d = np.nonzero(dr_2d < iap)[0]

    print(f"Total of {len(ind_sel)} particles in 3D, and {len(ind_sel_2d)} in 2D.")
    
    mstar_3d = np.bincount(soap_ind[ind_sel], weights=m[ind_sel], minlength=n_haloes)
    mstar_2d = np.bincount(soap_ind[ind_sel_2d], weights=m[ind_sel_2d], minlength=n_haloes)

    data[f'Mstar_{iap:.0f}kpc'] = mstar_3d
    data[f'Mstar_proj_{iap:.0f}kpc'] = mstar_2d


with h5.File(output_file, 'w') as o:
    for key in data:
        o[key] = data[key]
    




