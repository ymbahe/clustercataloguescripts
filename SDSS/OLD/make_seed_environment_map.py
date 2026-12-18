"""
Generate the seed classification images.

This is spun out from SDSS-clusters_halofinding.ipynb, but should (possibly
with minor changes) also apply to the GAMA and EAGLE images.

Started 20 Jan 2026.

Overhauled 1 Apr 2026 for "March 2026" revision

"""

import numpy as np
import h5py as h5
import os
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from matplotlib.colors import Normalize
import matplotlib.image as mpimg
from importlib import reload

from astropy.io import fits
from astropy import units as u
from astropy.table import Table
from astropy.coordinates import SkyCoord, search_around_sky
from astropy.cosmology import Planck18, LambdaCDM
from astropy import constants as const

from pdb import set_trace


# ----------- Define input data  ------------

base_dir = '/Users/ybahe/Projects/ColibreSatelliteQuenching/DATA/SDSS'

phot_file = f'{base_dir}/PhotX.fits'
sg_file = f'{base_dir}/SpecGalSelect.fits'

seed_file = f'{base_dir}/S0-9p7-Seeds.dat'
seedvalue_file = f'{base_dir}/SeedValues_S0-9p7.hdf5'
superseed_file = f'{base_dir}/S0-9p7-SuperSeeds.dat'

# Directory containing the (plain) input images
image_dir = f'{base_dir}/IMAGES/SeedImages/S0/'

# Directory in which to store the generated overview maps
plot_dir = f'{base_dir}/IMAGES/SeedMapsV3/S0/'

overwrite_existing = False

# Maximum delta-v offset for consideration, in km/s
dvmax = 1000  

# Redshift limits for acceptable galaxies. +/- 0.005 around
# seed selection range, to account for peculiar velocities.
z_min = 0.000
z_max = 0.025

# ------------- Load data ----------------

print("Load data...")
seeds = Table.read(seed_file, format='ascii')
nseeds = len(seeds)

sg = Table.read(sg_file, format='fits')
photx = Table.read(phot_file, format='fits')

with h5.File(seedvalue_file, 'r') as f:
    for key in ['LogMass50', 'LogMass16', 'LogMass84', 'PCentral']:
        seeds[key] = f[key][...]

# General data preparation. In particular, set up sky coordinate objects for
# both the seeds and all galaxies
c_all = SkyCoord(
    ra=sg['RA']*u.degree, dec=sg['DEC']*u.degree, frame='icrs')
c_seeds = SkyCoord(
    ra=seeds['RA']*u.degree, dec=seeds['DEC']*u.degree, frame='icrs')



# ==============  Image generation!  =========================

# Set up a reverse index from SpecGal to the seeds. This will be empty for most,
# as the majority of galaxies are not seeds.
sg['SeedIndex'] = np.zeros(len(sg), dtype=int) - 1
sg['SeedIndex'][seeds['GalaxyIndex']] = np.arange(len(seeds))

# Set up a normalizer for plotting
norm = Normalize(vmin=-dvmax, vmax=dvmax)

# Identify the superseeds, for which images should be generated.
sseed = Table.read(superseed_file, format='ascii')
ind_superseed = sseed['SeedIndex']
gi_superseed = sseed['GalaxyIndex']
print("Number of superseeds to process:", len(ind_superseed))

nct = 0
for iiseed, seed_gi in enumerate(seeds['GalaxyIndex']):

    if iiseed != 637: continue

    # Skip if this is not a superseed
    if ~np.isin(iiseed, ind_superseed): continue

    plot_file = f'{plot_dir}/Seed_S{iiseed}_G{seed_gi}_LargeMap.png'
    if not overwrite_existing:
        if os.path.isfile(plot_file): continue

    nct += 1
    print(nct, iiseed, seed_gi)

    # Set up figure layout
    fig = plt.figure(figsize=(10, 10))
    ax1 = plt.subplot(1, 1, 1)

    # Load basic data of current seed
    ra = sg['RA'][seed_gi]
    dec = sg['DEC'][seed_gi]
    zred = sg['Redshift'][seed_gi]
    zred_cosmo = sg['CosmoRedshift'][seed_gi] if 'CosmoRedshift' in sg.columns else zred


    # Position and velocity offset of galaxies from current seed
    dra = (sg['RA'] - ra) * np.cos(dec * np.pi / 180)
    ddec = sg['DEC'] - dec
    dvz = (sg['Redshift'] - zred) * 3e5
    dpos_vis = np.vstack((dra, ddec)).T

    # Find the subset of galaxies that are broadly near the seed. We don't care about any others.    
    # Also flag those that are within the redshift range.
    deg_per_mpc = Planck18.arcsec_per_kpc_proper(zred_cosmo).value * 1000 / 3600
    ind_field_all = np.nonzero(
        (np.abs(dra) < 5.0 * deg_per_mpc) &
        (np.abs(ddec) < 5.0 * deg_per_mpc)
    )[0]
    sgf = sg[ind_field_all]
    sgf['DeltaPos'] = dpos_vis[ind_field_all]
    sgf['DeltaVZ'] = dvz[ind_field_all]
    sgf['DeltaRA'] = dra[ind_field_all]
    sgf['DeltaDEC'] = ddec[ind_field_all]
    sgf['GalaxyIndex'] = ind_field_all

    sgf['FlagInZRange'] = np.zeros(len(sgf), dtype=bool)
    subind_in = np.nonzero(np.abs(sgf['DeltaVZ']) < dvmax)[0]
    sgf['FlagInZRange'][subind_in] = True

    # Now a similar (but less involved) thing for *all* photo sources
    dra_all = (photx['RA'] - ra) * np.cos(dec * np.pi / 180)
    ddec_all = photx['DEC'] - dec
    ind_phot_field_all = np.nonzero(
        (np.abs(dra_all) < 5.0 * deg_per_mpc) &
        (np.abs(ddec_all) < 5.0 * deg_per_mpc)
    )[0]
    pxf = photx[ind_phot_field_all]
    pxf['DeltaRA'] = dra_all[ind_phot_field_all]
    pxf['DeltaDEC'] = ddec_all[ind_phot_field_all]
    pxf['DeltaPos'] = np.vstack((pxf['DeltaRA'], pxf['DeltaDEC'])).T
    pxf['mr'] = pxf['petroMag_r'] - pxf['extinction_r']

    # ---------------------
    # Plots 1/2/3 -- fields
    # ---------------------

    tags = np.nonzero((np.abs(seeds['Redshift'] - zred) < 0.2) | (seeds['LogMstar'] > 11.5))[0]
    gi_tags_seed = seeds['GalaxyIndex']

    axes = [ax1]
    for iiplot, rcut_mpc in enumerate([5.0]):
            
        ax = axes[iiplot]    

        if iiplot == 0 and len(pxf) < 1000:
            ax.scatter(pxf['DeltaRA'], pxf['DeltaDEC'], s=2, edgecolor='none', color='grey')

        # Define the current size ("cut") in degrees
        rcut_deg = rcut_mpc * deg_per_mpc

        # Find galaxies in the current field. Split them into "in" (close in dz),
        # and "out" (not close, but also not too far).
        subind_field = np.nonzero(np.max(np.abs(sgf['DeltaPos'][:, :2]), axis=1) < rcut_deg)[0]
        sgff = sgf[subind_field]
        si_in = np.nonzero(np.abs(sgff['DeltaVZ']) < dvmax)[0]
        si_out = np.nonzero((np.abs(sgff['DeltaVZ']) >= dvmax) & (np.abs(sgff['DeltaVZ']) < 5 * dvmax))[0]

        # Plot the "in" and "out" galaxies, separately (different symbols)        
        sc = ax.scatter(
            sgff['DeltaRA'][si_in], sgff['DeltaDEC'][si_in], s=((sgff['LogMstar'][si_in] - 8.5) * 3)**3,
            c=sgff['DeltaVZ'][si_in], vmin=-dvmax, vmax=dvmax,
            edgecolor='black', linewidth=0.3, cmap=plt.cm.coolwarm
        )
        ax.scatter(
            sgff['DeltaRA'][si_out], sgff['DeltaDEC'][si_out], s=((sgff['LogMstar'][si_out] - 8.5) * 3)**3,
            edgecolor=plt.cm.coolwarm(norm(sgff['DeltaVZ'][si_out])), facecolor='none', linewidth=0.3
        )

        # Work out which of the neighbour galaxies are seeds

        # First, the subset of in-field galaxies that are tags
        si_tag = np.nonzero(np.isin(sgff['GalaxyIndex'], gi_tags_seed))[0]

        # Then, split these into 'superseeds' and 'not superseeds'
        ssi_tag_ss = np.nonzero(
            np.isin(sgff['GalaxyIndex'][si_tag], gi_superseed))[0]
        ssi_tag_nss = np.nonzero(
            ~np.isin(sgff['GalaxyIndex'][si_tag], gi_superseed))[0]      
        
        sgff['IsTagSS'] = np.zeros(len(sgff), dtype=bool)
        sgff['IsTagNSS'] = np.zeros(len(sgff), dtype=bool)
        sgff['IsTagSS'][si_tag[ssi_tag_ss]] = True
        sgff['IsTagNSS'][si_tag[ssi_tag_nss]] = True

        # Annotate both, with different colours (black for SS, purple NSS)
        ax.scatter(
            sgff['DeltaRA'][si_tag[ssi_tag_ss]], sgff['DeltaDEC'][si_tag[ssi_tag_ss]],
            s=200, marker='D', edgecolor='black', facecolor='none'
        )
        ax.scatter(
            sgff['DeltaRA'][si_tag[ssi_tag_nss]], sgff['DeltaDEC'][si_tag[ssi_tag_nss]],
            s=200, marker='D', edgecolor='purple', facecolor='none'
        )
        for iii, isi in enumerate(si_tag):
            tcolor = 'black' if sgff['IsTagSS'][isi] else 'purple'
            ax.annotate(
                f'{sgff['SeedIndex'][isi]}',
                (sgff['DeltaRA'][isi], sgff['DeltaDEC'][isi]),
                xytext=(-4, 4), textcoords='offset points', fontsize=8,
                ha='right', color=tcolor
            )
        
        phi = np.arange(0, 2.001*np.pi, 0.0001)
        for ir, r_mpc in enumerate([0.25, 0.5, 1.0, 2.0]):
            r_deg = r_mpc * deg_per_mpc
            colours = ['orange', 'forestgreen', 'purple', 'black']
            ax.plot(np.cos(phi) * r_deg, np.sin(phi) * r_deg, color=colours[ir], linestyle=':', linewidth=0.5)
        
        ax.set_xlim(rcut_deg, -rcut_deg)
        ax.set_ylim(-rcut_deg, rcut_deg)

        # Special addition for Panel 1: Seed index
        if iiplot == 0:
            ax1.text(rcut_deg * 4.8/5, rcut_deg * 4.8/5, f'Seed {iiseed} [{seed_gi}]', va='top', ha='left')
            si_tag_out = np.nonzero(~np.isin(gi_tags_seed, sgff['GalaxyIndex']))[0]
            #if len(si_tag_out) > 0:
            #    ax1.text(-rcut_deg * 4.8/5, rcut_deg * 4.8/5,
            #             f'{np.array(tags)[si_tag_out]}', va='top', ha='right', fontsize=12)
            if len(gi_tags_seed) == 0:
                ax1.text(-rcut_deg * 4.8/5, rcut_deg * 4.8/5, '(No tags)', va='top', ha='right')

        # Second special addition: write stellar mass and dvz
        if iiplot == 2 or iiplot == 1:
            ind_v = np.nonzero(np.abs(sgff['DeltaVZ']) < dvmax)[0]
            sgffm = sgff[ind_v]
            if len(ind_v) > 20:
                sorter = np.argsort(-sgffm['LogMstar'])
                sgffm = sgffm[sorter[:20]]
            for iii in range(len(sgffm)):
                delta_vz = sgffm['DeltaVZ'][iii]
                lms_ii = sgffm['LogMstar'][iii]
                ax.annotate(
                    f'{sgffm['GalaxyIndex'][iii]}' '\n' f'[{lms_ii:.2f}, {delta_vz:.1f} km/s]',
                    (sgffm['DeltaRA'][iii], sgffm['DeltaDEC'][iii]),
                    xytext=(2, 2), textcoords='offset points', fontsize=4
                )

    ax1.grid(linestyle='--', linewidth=0.7, color='black', alpha=0.5)
    plt.tight_layout()   
    plt.savefig(plot_file, dpi=300)
    
    plt.close()
