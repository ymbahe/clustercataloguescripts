import h5py as h5
import numpy as np

from scipy.spatial import cKDTree
from astropy.cosmology import Planck18
import sophia.haloes
import argparse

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
parser.add_argument('--run')
parser.add_argument('--variant', default='FIDUCIAL')
parser.add_argument('--isnap', type=int, default=78)
parser.add_argument('--scatter', type=float, default=0.1)
parser.add_argument('--mstarlim', type=float)
args = parser.parse_args()

from pdb import set_trace

def periodic_wrapping(q, boxsize):
        return (q + boxsize/2) % boxsize - boxsize/2

isnap = args.isnap
if args.run == 'L1000N3600':
    boxsize = 1000
    level = 'm8'
    lcode = 'L1m8'
elif args.run == 'L2800N5040':
    boxsize = 2800
    level = 'm9'
    lcode = 'L2p8m9'
elif args.run == 'L1000N1800':
    boxsize = 1000
    level = 'm9'
    lcode = 'L1m9'
elif args.run == 'L0200N0360':
    boxsize = 200
    level = 'm9'
    lcode = 'L0p2m9'

if args.variant == 'FIDUCIAL':
    vcode = ''
else:
    vcode = f'-{args.variant}'
    
mstar_scatter_dex = args.scatter

soap_dir = (
    f'/cosma8/data/dp004/flamingo/Runs/{args.run}/HYDRO_{args.variant}/SOAP-HBT')
soap_file = soap_dir + f'/halo_properties_{isnap:04d}.hdf5'
mstar_file = (
    f'/cosma8/data/dp004/dc-bahe1/COLIBRE/Flamingo_Mstar_{lcode}{vcode}_S{isnap}.hdf5')

if level == 'm9':
    mstarcoda = '50kpc'
    mstarlim = 10.9 ## NON-STANDARD! SHOULD BE 10.0
elif level == 'm8':
    mstarcoda = '20kpcC'
    mstarlim = 9.0

if args.mstarlim is not None:
    mstarlim = args.mstarlim
    
#fraccode = f'{sub_fraction*100:.0f}p'.replace('.', 'p') if sub_fraction is not None else '100p'
sccode = f'{mstar_scatter_dex:.1f}'.replace('.', 'p')
mstarcode = f'{mstarlim:.1f}'.replace('.', 'p')
output_file = (
    '/cosma8/data/dp004/dc-bahe1/COLIBRE/FlamingoObsData/'
    f'FlamingoExtract_{lcode}{vcode}_msc{sccode}_S{isnap}_{mstarcoda}_ML{mstarcode}.hdf5'
)

# Load required catalogue data
with h5.File(soap_file, 'r') as f:

    print("ExpansionFactor...")
    aexp = f['Header'].attrs['Scale-factor'][0]
    boxsize = f['Header'].attrs['BoxSize'][0] * aexp

    print(f"a = {aexp}, boxsize = {boxsize}")
    
    print("Mstar50...")
    mstar50 = f['ExclusiveSphere/50kpc/StellarMass'][...] * 1e10
    mstar50 = np.log10(mstar50)
        
    print("Coordinates...")
    pos = f['InputHalos/HaloCentre'][...] * aexp

    print("Centre flag...")
    cenflag = f['InputHalos/IsCentral'][...]

    print("Central...")
    censhi = f['SOAP/HostHaloIndex'][...]
    ind_cen = np.nonzero(cenflag == 1)[0]
    censhi[ind_cen] = ind_cen
    
    print("M200...")
    m200 = f['SO/200_crit/TotalMass'][...] * 1e10
    m200 = m200[censhi]
    
    print("Velocity...")
    vel = f['ExclusiveSphere/50kpc/CentreOfMassVelocity'][...] * aexp

if level == 'm8':
    with h5.File(mstar_file, 'r') as f:
        print("Mstar...")

        if mstarcoda == '30kpcC':
            mstar_20c = np.log10(f['Mstar_30kpc'][...] * 1e10)
            cf = np.clip(0.35 * (mstar_20c - 10.9), 0, None)
            mstar_20c -= cf
        elif mstarcoda == '20kpcC':
            mstar_20c = np.log10(f['Mstar_20kpc'][...] * 1e10)
            cf = np.clip(0.3 * (mstar_20c - 11.3), 0, None)
            mstar_20c -= cf
        else:
            print(f"Unknown mstarcoda '{mstarcoda}'")
            
        mstar = np.copy(mstar50)
        ind_high = np.nonzero(mstar_20c > 10.5)[0]
        mstar[ind_high] = mstar_20c[ind_high]

elif level == 'm9':
    mstar = mstar50
else:
    raise ValueError(level)
        
rng = np.random.default_rng(seed=42)
dmstar = rng.normal(scale=mstar_scatter_dex, size=len(mstar))
mstar_sc = mstar + dmstar
    
ind_gal = np.nonzero(mstar_sc > mstarlim)[0]
n_gal = len(ind_gal)
print(f"There are {n_gal} galaxies in total.")

revind = np.zeros(np.max(ind_gal) + 1, dtype=int) - 1
revind[ind_gal] = np.arange(len(ind_gal))

with h5.File(output_file, 'w') as o:
    o['SOAPIndex'] = ind_gal
    o['LogMstar'] = mstar_sc[ind_gal]
    o['LogMstarTrue'] = mstar[ind_gal]
    o['LogMstarTrue50kpc'] = mstar50[ind_gal]
    o['Coordinates'] = pos[ind_gal, :]
    o['CentralFlag'] = cenflag[ind_gal]
    o['CentralSHI'] = revind[censhi[ind_gal]]
    o['Velocity'] = vel[ind_gal, :]
    o['M200'] = m200[ind_gal]
    o['Boxsize'] = boxsize
    o['LogMstarScatter'] = mstar_scatter_dex
    o['SnapshotIndex'] = isnap
    
