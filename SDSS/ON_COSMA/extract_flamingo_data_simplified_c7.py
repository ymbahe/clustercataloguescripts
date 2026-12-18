import h5py as h5
import numpy as np

from scipy.spatial import cKDTree
from astropy.cosmology import Planck18
import sophia.haloes
import argparse

from pdb import set_trace

try:
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
except ModuleNotFoundError:
    print("ALT!")
    MPI = None
    rank = 0
    size = 1

print("Parsing input arguments...")
parser = argparse.ArgumentParser(description="Build flamingo data.")
parser.add_argument('--datafile')
parser.add_argument('--lcode')
parser.add_argument('--mstarcoda')
parser.add_argument('--fraction', type=float)
parser.add_argument('--mstarlim', type=float)
parser.add_argument('--mseedlim', type=float)
parser.add_argument('--aperture', default='inclusive')
parser.add_argument('--zred', type=float, default=0.0)
parser.add_argument('--projaxis', default='z')
parser.add_argument('--usetruemstar', action='store_true')

args = parser.parse_args()

def periodic_wrapping(q, boxsize):
        return (q + boxsize/2) % boxsize - boxsize/2

sub_fraction = args.fraction
aperture = args.aperture

# Read in limiting stellar and seed mass. Zero if not specified, i.e. include everything.
mstarlim = mstar_lim_seed = 0
if args.mstarlim is not None:
    mstarlim = args.mstarlim
if args.mseedlim is not None:
    mstar_lim_seed = args.mseedlim

# Load data
with h5.File(f'/snap7/scratch/dp004/dc-bahe1/FlamingoObsData/{args.datafile}', 'r') as f:
    cenflag = f['CentralFlag'][...]
    censhi = f['CentralSHI'][...]
    soapindex = f['SOAPIndex'][...]
    pos = f['Coordinates'][...]
    if args.usetruemstar:
        mstar = f['LogMstarTrue'][...]
        scatter = 0.0
    else:
        mstar = f['LogMstar'][...]
        scatter = f['LogMstarScatter'][...]
    if 'LogMstarTrue50kpc' in f:
        mstar50 = f['LogMstarTrue50kpc'][...]
    else:
        mstar50 = None
    vel = f['Velocity'][...]
    m200 = f['M200'][...]
    isnap = f['SnapshotIndex'][...]
    boxsize = f['Boxsize'][...]
    #scatter = 0.1
    #isnap = 78
    #boxsize = 2800.0
print(f"Loaded data for {len(cenflag)} galaxies.")


fraccode = f'{sub_fraction*100:.0f}p'.replace('.', 'p') if sub_fraction is not None else '100p'
mstarcode = f'{mstarlim:.1f}'.replace('.', 'p')
mseedcode = f'{mstar_lim_seed:.1f}'.replace('.', 'p')
sccode = f'{scatter:.1f}'.replace('.', 'p')

output_file = (
    '/snap7/scratch/dp004/dc-bahe1/FlamingoObsData/'
    f'FlamingoObsData_{args.lcode}{args.projaxis}_{fraccode}-msc{sccode}_S{isnap}_{args.mstarcoda}_{aperture}_ML{mstarcode}-Msmin{mseedcode}_J26.hdf5.{rank}'
)

ind_gal = np.nonzero(mstar > mstarlim)[0]
n_gal = len(ind_gal)
print(f"There are {n_gal} (massive enough) galaxies in total.")

subind_seed = np.nonzero((mstar[ind_gal] > mstar_lim_seed))[0]
ind_seed = ind_gal[subind_seed]
n_seed = len(ind_seed)
print(f"There are {n_seed} seed galaxies.")


# Select a random subset, if desired
rng = np.random.default_rng(seed=42)
if sub_fraction is not None:
    sub_ind = rng.choice(
        len(ind_gal), size=int(len(ind_gal) * sub_fraction), replace=False)
    ind_ngbgal = ind_gal[sub_ind]
else:
    ind_ngbgal = ind_gal

# Build a tree of all galaxies, for easier neighbour finding
print("Tree building...")
tree = cKDTree(pos[ind_ngbgal, :], boxsize=boxsize)

# Set up outputs
veldisp = np.zeros((n_seed, 4))
velmean = np.zeros((n_seed, 4))
ngal = np.zeros((n_seed, 4), dtype=int)
mstar_ap = np.zeros((n_seed, 4))
dcom_ap = np.zeros((n_seed, 4))
mstar_cen = mstar[ind_seed]
ngal_tot = np.zeros(n_seed)
mstar_ap_max = np.zeros((n_seed, 4))
dproj_ap_max = np.zeros((n_seed, 4))
dvz_ap_max = np.zeros((n_seed, 4))
dproj_mm = np.zeros((n_seed, 3))
dvz_mm = np.zeros((n_seed, 3))

# Distance of each seed from its central. NOT a feature, but stored for
# possible ancillary use.
rev_soap = np.zeros(np.max(soapindex)+1, dtype=int) - 1
rev_soap[soapindex] = np.arange(len(soapindex))
dpos_cen = periodic_wrapping(
    pos[ind_seed, :] - pos[rev_soap[censhi[ind_seed]], :], boxsize)
d3d_cen = np.sqrt(dpos_cen[:, 0]**2 + dpos_cen[:, 1]**2 + dpos_cen[:, 2]**2)
d2d_cen = np.sqrt(dpos_cen[:, 0]**2 + dpos_cen[:, 1]**2)
del dpos_cen

ind_nocen = np.nonzero(
    (censhi[ind_seed] < 0) | (rev_soap[censhi[ind_seed]] < 0))[0]
d3d_cen[ind_nocen] = np.nan
d2d_cen[ind_nocen] = np.nan
del rev_soap, soapindex

set_trace()

# Gather galaxy data in a structure for processing
gdata = {
    'Coordinates': pos[ind_ngbgal, :],
    'Velocities': vel[ind_ngbgal, :],
    'Logmstar': mstar[ind_ngbgal],
    'Tree': tree,
    'Boxsize': boxsize
}

exc_ap = True if aperture == 'exclusive' else False

all_seed_data = None
print(f"Now going through {n_seed} seed galaxies...")

n_tick = 0
for iiseed, iseed in enumerate(subind_seed):

    # Split seeds over available ranks
    if iiseed % size != rank: continue
    
    n_tick += 1
    if iiseed % 1000 == 0: print(iiseed)

    target = {
        'Coordinates': pos[ind_gal[iseed], :],
        'Velocity': vel[ind_gal[iseed], :],
        'Logmstar': mstar[ind_gal[iseed]]
    }
    
    iseed_data = sophia.haloes.get_feature_data(
        gdata, target=target, exclusive_apertures=exc_ap,
        measure_time=False, target_is_active=True, exclude_centre=True,
        redshift_for_hubble=args.zred, projection_axis=args.projaxis)

    if all_seed_data is None:
        all_seed_data = {}
        for key in iseed_data:
            shape = list(iseed_data[key].shape)
            shape.insert(0, n_seed)
            all_seed_data[key] = np.zeros(
                shape=shape, dtype=iseed_data[key].dtype)
    for key in iseed_data:
        all_seed_data[key][iiseed, ...] = iseed_data[key]

    # Write output periodically - not just at the end...
    if n_tick >= 1000000 and all_seed_data is not None:
        with h5.File(output_file, 'w') as o:
            for key in all_seed_data:
                o[key] = all_seed_data[key]

            # And also store the true information!
            o['M200'] = m200[ind_seed]
            if mstar50 is not None:
                o['LogMstar50kpc'] = mstar50[ind_seed]
            o['CenFlag'] = cenflag[ind_seed]
            o['SeedIndex'] = ind_seed
            o['SeedGalIndex'] = subind_seed
            o['D3D'] = d3d_cen
            o['D2D'] = d2d_cen
        n_tick = 0
            
# Write everything at the end!
if all_seed_data is not None:
    with h5.File(output_file, 'w') as o:
        for key in all_seed_data:
            o[key] = all_seed_data[key]
        
        # And also store the true information!
        o['M200'] = m200[ind_seed]
        if mstar50 is not None:
            o['LogMstar50kpc'] = mstar50[ind_seed]
        o['CenFlag'] = cenflag[ind_seed]
        o['SeedIndex'] = ind_seed
        o['SeedGalIndex'] = subind_seed
        o['D3D'] = d3d_cen
        o['D2D'] = d2d_cen
