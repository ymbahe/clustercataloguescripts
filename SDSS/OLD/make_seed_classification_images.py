"""
Generate the seed classification images.

This is spun out from SDSS-clusters_halofinding.ipynb, but should (possibly
with minor changes) also apply to the GAMA and EAGLE images.

Started 20 Jan 2026.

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

#wjgal_file = f'{base_dir}/WiscLowzGalaxies_Dec25.tab'
#wjgal_file = f'{base_dir}/WiscLowzGalaxies_Jan26_zmax0p06.dat'
#wjgal_file = f'{base_dir}/WiscLowzGalaxies_Jan26_zmax0p065-M10p0.dat' #WiscLowzGalaxies_Jan26_zmax0p10-M10p4.dat'
wjgal_file = f'{base_dir}/WiscLowzGalaxies_Jan26_z0p00-0p025-M10p0.dat'
wg_file = f'{base_dir}/WisconsinGalaxiesFull.dat'
seed_file = f'{base_dir}/WBJ0-10p0-Seeds.dat'
seedvalue_file = (base_dir +
    '/SeedValues_WBJ0-10p0_L2p8m9-90p-msc0p1_50kpc_VSL-NMIN100-PCLOGM-FIXMSTAR.hdf5')

superseed_file = f'{base_dir}/WBJ0-10p0-SuperSeeds.dat'

#wjgal_file = f'{base_dir}/WiscLowzGalaxies_Jan26_zlim0p06.tab'
#seed_file = f'{base_dir}/WBJZ-Seeds.dat'

# Directory containing the (plain) input images
image_dir = f'{base_dir}/IMAGES/SeedImages/WBJ0/'

# Directory in which to store the generated overview maps
plot_dir = f'{base_dir}/IMAGES/SeedMapsV2/WBJ0/'

prefix = 'WBJ0'
overwrite_existing = False

# Maximum delta-v offset for consideration, in km/s
dvmax = 1000  

# Redshift limits for acceptable galaxies. +/- 0.005 around
# seed selection range, to account for peculiar velocities.
z_min = 0.005
z_max = 0.020

# ------------- Load data ----------------

print("Load data...")
seeds = Table.read(seed_file, format='ascii')
nseeds = len(seeds)

wjgal = Table.read(wjgal_file, format='ascii')
wg = Table.read(wg_file, format='ascii')

with h5.File(seedvalue_file, 'r') as f:
    for key in ['LogMass50', 'LogMass16', 'LogMass84', 'PCentral']:
        seeds[key] = f[key][...]

# General data preparation. In particular, set up sky coordinate objects for
# both the seeds and all galaxies
c_all = SkyCoord(
    ra=wjgal['RA']*u.degree, dec=wjgal['DEC']*u.degree, frame='icrs')
c_seeds = SkyCoord(
    ra=seeds['RA']*u.degree, dec=seeds['DEC']*u.degree, frame='icrs')


# ============= Generate neigbour tags ==============================

print(f"Generate neighbour tags...")

# Convert M200 to R200. We use the upper limit of the estimated mass range
# to be on the safe side here.
rhoc = Planck18.critical_density(seeds['Redshift']).to_value('Msun Mpc**-3')
seeds['R200'] = (3 * 10.0**seeds['LogMass84'] / (800 * np.pi * rhoc))**(1/3)
print(seeds['R200'][0])

# Initialize the 'tag' structure. This is just a list-of-lists, with one entry
# for each seed that lists all other seeds that 'tag' it. It can be empty.
tags = []
for iiseed in range(nseeds):
    tags.append([])

# Loop through each seed and find other seeds to tag
for iiseed in range(nseeds):
        
    # Pull out the data we need for the current seed
    seed_ra = seeds['RA'][iiseed]
    seed_dec = seeds['DEC'][iiseed]
    seed_zred = seeds['Redshift'][iiseed]
    seed_r200 = seeds['R200'][iiseed]
    seed_logmstar = seeds['LogMstar'][iiseed]

    # Find the search radius around it (3 r200) in arcsec
    r_search_mpc = seed_r200 * 3
    r_search_arcsec = (
        r_search_mpc * 1000 * Planck18.arcsec_per_kpc_proper(seed_zred).value)
    
    # Find neighbouring seeds. Abort if there are none.
    c_seed = SkyCoord(ra=seed_ra*u.degree, dec=seed_dec*u.degree, frame='icrs')
    drproj = c_seeds.separation(c_seed).to('arcsec').value
    ind_ngb = np.nonzero(
        (drproj <= r_search_arcsec) & (np.arange(nseeds) != iiseed))[0]
    if len(ind_ngb) == 0:
        continue

    # Now check which of these neighbours are actually massive enough, and
    # close in redshift enough, to care.
    dzred_ngb = seeds['Redshift'][ind_ngb] - seed_zred
    dvz_ngb = dzred_ngb * 3e5
    subind_tag = np.nonzero(
        (np.abs(dvz_ngb) < 1500.0)
        & (seeds['LogMstar'][ind_ngb] <= seed_logmstar + 0.5)
    )[0]
    if len(subind_tag) == 0:
        continue
    ind_tag = ind_ngb[subind_tag]

    #if iiseed == 406: set_trace()

    # Final step: add the current seed to each of the tagged seeds' lists.
    for iitag in ind_tag:
        if iiseed not in tags[iitag]:
            tags[iitag].append(iiseed)

print("Done generating neighbour tags.")
#set_trace()

# ==============  Image generation!  =========================

# Set up a reverse index from WJGal to the seeds. This will be empty for most,
# as the majority of galaxies are not seeds.
wjgal['SeedIndex'] = np.zeros(len(wjgal['RA']), dtype=int) - 1
wjgal['SeedIndex'][seeds['GalaxyIndex']] = np.arange(len(seeds))

# Set up a normalizer for plotting
norm = Normalize(vmin=-dvmax, vmax=dvmax)

# Find the superseeds, i.e. the ones for which images should be generated.
# We cut both on mass and redshift, leaving a very small margin either side
# in case there are slight outliers.
sseed = Table.read(superseed_file, format='ascii')
ind_superseed = sseed['SeedIndex']
print("Number of superseeds to process:", len(ind_superseed))

nct = 0
for iiseed, iseed in enumerate(seeds['GalaxyIndex']):

    #iseed_nr = 10937
    iseed_nr = iseed
    plot_file = f'{plot_dir}/Seed_W{iiseed}_{prefix}{iseed_nr}.png'
    
    if not overwrite_existing:
        if os.path.isfile(plot_file): continue

    # For testing, only consider the first entry
    #if nct != 0: continue


    # Skip if this is not a superseed
    if ~np.isin(iiseed, ind_superseed): continue

    #if iiseed != 406: continue
    #if ~np.isin(iiseed, [935, 1253, 1579, 2298, 3227, 3323, 3693, 4294, 4721]): continue

    nct += 1

    print(nct, iiseed, iseed)

    fig = plt.figure(figsize=(20, 10))
    ax1 = plt.subplot(2, 4, 1)
    ax2 = plt.subplot(2, 4, 2)
    ax3 = plt.subplot(2, 4, 3)
    ax4 = plt.subplot(2, 4, 4)
    ax5 = plt.subplot(2, 4, 5)
    ax6 = plt.subplot(2, 4, 6)
    ax7 = plt.subplot(2, 4, 7)

    ra = wjgal['RA'][iseed]
    dec = wjgal['DEC'][iseed]
    zred = wjgal['Redshift'][iseed]
    
    # Full (galaxy) indices of this seed's tags
    ind_tags_seed = seeds['GalaxyIndex'][tags[iiseed]].data
    print(tags[iiseed])

    dra = (wjgal['RA'] - ra) * np.cos(dec * np.pi / 180)
    dra_all = (wg['RA'] - ra) * np.cos(dec * np.pi / 180)
    ddec = wjgal['DEC'] - dec
    ddec_all = wg['DEC'] - dec
    dvz = (wjgal['Redshift'] - zred) * 3e5
    deg_per_mpc = Planck18.arcsec_per_kpc_proper(zred).value * 1000 / 3600
    dpos_vis = np.vstack((dra, ddec)).T
    
    ind_field_all = np.nonzero(
        (np.abs(dra) < 5.0 * deg_per_mpc) &
        (np.abs(ddec) < 5.0 * deg_per_mpc)
    )[0]
    flag_all_in = np.zeros(len(ind_field_all), dtype=bool)
    subind_in = np.nonzero(np.abs(dvz[ind_field_all]) < dvmax)[0]
    flag_all_in[subind_in] = True
    
    # Plots 1/2/3 -- fields

    axes = [ax1, ax2, ax3]
    for iiplot, rcut_mpc in enumerate([5.0, 1.0, 0.3]):

        #print(f" ... Panel {iiplot}...")
            
        ax = axes[iiplot]    

        rcut_deg = rcut_mpc * deg_per_mpc
        ind_field = np.nonzero(np.max(np.abs(dpos_vis[ind_field_all, :2]), axis=1) < rcut_deg)[0]
        si_in = np.nonzero(flag_all_in[ind_field])[0]
        si_out = np.nonzero(~flag_all_in[ind_field])[0]
        ind_in = ind_field_all[ind_field[si_in]]
        ind_out = ind_field_all[ind_field[si_out]]
        field_inds = ind_field_all[ind_field]
        
        #print(len(ind_in))
        sc = ax.scatter(dpos_vis[ind_in, 0], dpos_vis[ind_in, 1], s=((wjgal['LogMstar'][ind_in] - 8.5) * 3)**3,
                    c=dvz[ind_in], vmin=-dvmax, vmax=dvmax, edgecolor='black', linewidth=0.3, cmap=plt.cm.coolwarm)
        #print(len(ind_out))
        ax.scatter(dpos_vis[ind_out, 0], dpos_vis[ind_out, 1], s=((wjgal['LogMstar'][ind_out] - 8.5) * 3)**3,
                    edgecolor=plt.cm.coolwarm(norm(dvz[ind_out])), facecolor='none', linewidth=0.3)

        # Work out which of the neighbour galaxies are 'tags' (i.e. potential
        # centrals of this one).

        # First, the subset of in-field galaxies that are tags
        si_tag = np.nonzero(np.isin(field_inds, ind_tags_seed))[0]

        # Then, split these into 'superseeds' and 'not superseeds'
        ssi_tag_ss = np.nonzero(
            np.isin(wjgal['SeedIndex'][field_inds[si_tag]], ind_superseed))[0]
        ssi_tag_nss = np.nonzero(
            ~np.isin(wjgal['SeedIndex'][field_inds[si_tag]], ind_superseed))[0]      

        # Annotate both, with different colours (black for SS, others purple)
        ax.scatter(
            dpos_vis[ind_field_all[ind_field[si_tag[ssi_tag_ss]]], 0],
            dpos_vis[ind_field_all[ind_field[si_tag[ssi_tag_ss]]], 1],
            s=200, marker='D', edgecolor='black', facecolor='none'
        )
        ax.scatter(
            dpos_vis[ind_field_all[ind_field[si_tag[ssi_tag_nss]]], 0],
            dpos_vis[ind_field_all[ind_field[si_tag[ssi_tag_nss]]], 1],
            s=200, marker='D', edgecolor='purple', facecolor='none'
        )
        for iii in range(len(si_tag)):
            tcolor = ('black' if wjgal['SeedIndex'][field_inds[si_tag[iii]]] in ind_superseed
                else 'purple')
            ax.annotate(
                f'{field_inds[si_tag[iii]]}' '\n'
                f'[{wjgal['SeedIndex'][field_inds[si_tag[iii]]]}]',
                (dpos_vis[ind_field_all[ind_field[si_tag[iii]]], 0],
                 dpos_vis[ind_field_all[ind_field[si_tag[iii]]], 1]),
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

        if iiplot == 0:
            ax1.text(rcut_deg * 4.8/5, rcut_deg * 4.8/5, f'Seed {iiseed} [{iseed}]', va='top', ha='left')
            si_tag_out = np.nonzero(~np.isin(ind_tags_seed, field_inds))[0]
            if len(si_tag_out) > 0:
                ax1.text(-rcut_deg * 4.8/5, rcut_deg * 4.8/5,
                         f'{np.array(tags[iiseed])[si_tag_out]}', va='top', ha='right', fontsize=12)
            if len(ind_tags_seed) == 0:
                ax1.text(-rcut_deg * 4.8/5, rcut_deg * 4.8/5, '(No tags)', va='top', ha='right')

        if iiplot == 2 or len(ind_in) <= 15:   
            #print(len(ind_in))
            for ii in ind_in:
                delta_vz = dvz[ii]
                lms_ii = wjgal['LogMstar'][ii]
                ax.annotate(f'{ii}' '\n' f'[{lms_ii:.2f}, {delta_vz:.1f} km/s]',
                             (dpos_vis[ii, 0], dpos_vis[ii, 1]), xytext=(2, 2),
                             textcoords='offset points', fontsize=4)

    #print(f"   ... Velocity histograms...")
    bins = np.arange(-dvmax, dvmax+1, 100)
    c_seed = SkyCoord(ra=ra*u.degree, dec=dec*u.degree, frame='icrs')
    r = c_all[ind_field_all].separation(c_seed).to('degree').value / deg_per_mpc
        
    ind_1 = np.nonzero((r < 1.0) & (np.abs(dvz[ind_field_all]) < dvmax))[0]
    ind_50 = np.nonzero((r < 0.5) & (np.abs(dvz[ind_field_all]) < dvmax))[0]
    ind_25 = np.nonzero((r < 0.25) & (np.abs(dvz[ind_field_all]) < dvmax))[0]

    ax4.hist(dvz[ind_field_all[ind_1]], bins=bins, color='grey', edgecolor='black');
    ax4.hist(dvz[ind_field_all[ind_50]], bins=bins, color='forestgreen', alpha=0.7);
    ax4.hist(dvz[ind_field_all[ind_25]], bins=bins, color='orange', alpha=0.7);
    
    m_1 = np.mean(dvz[ind_field_all[ind_1]])
    m_50 = np.mean(dvz[ind_field_all[ind_50]])
    m_25 = np.mean(dvz[ind_field_all[ind_25]])

    yr = ax4.get_ylim()
    ax4.plot((m_1, m_1), yr, color='grey', linestyle='--')
    ax4.plot((m_50, m_50), yr, color='forestgreen', linestyle='--') 
    ax4.plot((m_25, m_25), yr, color='orange', linestyle='--')
    ax4.set_ylim(yr)

    #print(f"   ... Image [50 kpc]...")
    img = mpimg.imread(f'{image_dir}/SDSS_Seed{iiseed}_WBJ{iseed}_50kpc_HR.jpg')
    ax5.imshow(img, extent=[50, -50, -50, 50])
    ax5.set_xticks([])
    ax5.set_yticks([])
    ax5.set_xlim(50, -50)
    ax5.set_ylim(-50, 50)

    #print(f"   ... Image [1000 kpc]...")
    img = mpimg.imread(f'{image_dir}/SDSS_Seed{iiseed}_WBJ{iseed}_1000kpc_HR.jpg')
    ax6.imshow(img, extent=[1, -1, -1, 1])
    ax6.set_xticks([])
    ax6.set_yticks([])
    ax6.set_xlim(1, -1)
    ax6.set_ylim(-1, 1)

    #print(f"   ... Image [300 kpc]...")
    img = mpimg.imread(f'{image_dir}/SDSS_Seed{iiseed}_WBJ{iseed}_300kpc_HR.jpg')
    ax7.imshow(img, extent=[0.3, -0.3, -0.3, 0.3])
    ax7.set_xticks([])
    ax7.set_yticks([])
    ax7.set_xlim(0.3, -0.3)
    ax7.set_ylim(-0.3, 0.3)

    for iax, ax in enumerate([ax6, ax7]):

        #print(f"   ... plot on galaxies [{iax}]...")
        lwx = 0.2 if iax == 0 else 0.3
        imsize = 1.0 if iax == 0 else 0.3
        badz = np.nonzero(((wg['Redshift'] < z_min) | (wg['Redshift'] > z_max))
                          & (np.abs(dra_all / deg_per_mpc) < imsize) & (np.abs(ddec_all / deg_per_mpc) < imsize))[0]
        goodz = np.nonzero((wg['Redshift'] >= z_min) & (wg['Redshift'] <= z_max)
                          & (np.abs(dra_all / deg_per_mpc) < imsize) & (np.abs(ddec_all / deg_per_mpc) < imsize))[0]
        #print(len(badz))
        #print(len(goodz))
        ax.scatter(dra_all[badz] / deg_per_mpc, ddec_all[badz] / deg_per_mpc, s=50 * (iax+1),
                   edgecolor='indianred', facecolor='none', linewidth=lwx, linestyle=':')
        ax.scatter(dra_all[goodz] / deg_per_mpc, ddec_all[goodz] / deg_per_mpc, s=50 * (iax+1),
                   edgecolor='limegreen', facecolor='none', linewidth=0.3, linestyle=':')
        
        rcut_deg = 1.0 * deg_per_mpc if iax == 0 else 0.3 * deg_per_mpc
        ind_field = np.nonzero(np.max(np.abs(dpos_vis[ind_field_all, :2]), axis=1) < rcut_deg)[0]
        si_in = np.nonzero(flag_all_in[ind_field])[0]
        si_out = np.nonzero(~flag_all_in[ind_field])[0]
        ind_in = ind_field_all[ind_field[si_in]]
        ind_out = ind_field_all[ind_field[si_out]]
        #print(len(ind_in))
        #print(len(ind_out))
        ax.scatter(dpos_vis[ind_in, 0] / deg_per_mpc, dpos_vis[ind_in, 1] / deg_per_mpc, s=50*(iax+1),
                   edgecolor='white', facecolor='none', linewidth=0.5, linestyle=':')
        ax.scatter(dpos_vis[ind_out, 0] / deg_per_mpc, dpos_vis[ind_out, 1] / deg_per_mpc, s=50*(iax+1),
                   edgecolor='lightgrey', facecolor='none', linewidth=0.3, linestyle=':')

    #print(f"   ... color bar...")
    ax8 = fig.add_axes((0.77, 0.42, 0.2, 0.03))
    cb = plt.colorbar(sc, cax=ax8, orientation='horizontal')
    cb.ax.set_title(r'$\Delta v$ [km s$^{-1}$]')

    #print(f"   ... final panel...")
    ax9 = fig.add_axes((0.77, 0.02, 0.2, 0.36))
    ax9.set_axis_off()

    ax9.set_xlim(0, 1)
    ax9.set_ylim(0, 1)
    
    for iims, ilms in enumerate([9.0, 9.5, 10.0, 10.5, 11.0, 11.5, 12.0, 12.5]):
        s=((ilms - 8.5) * 3)**3
        ax9.scatter(0.01 + (0.04 + 0.2 * np.sqrt(s)/100) * (iims % 9), 0.7 - (iims // 9) * 0.4,
                    marker='o', s=s, edgecolor='black', linewidth=0.3, facecolor='grey')
        ax9.text(0.01 + (0.04 + 0.2 * np.sqrt(s)/100) * (iims % 9), 0.5 - (iims // 9) * 0.4, f'{ilms:.1f}',
                ha='center')

    ax9.text(0.01, 0.3, r'$\log_{10}\, M_\mathrm{star} = ' f'{wjgal['LogMstar'][iseed]:.2f}' r'$', va='bottom')

    logm200 = seeds['LogMass50'][iiseed]
    logm200_up = seeds['LogMass84'][iiseed] - logm200
    logm200_low = logm200 - seeds['LogMass16'][iiseed]
    ax9.text(0.01, 0.14, r'$\log_{10}\, M_\mathrm{200c} = ' f'{logm200:.2f}' r'^{+' f'{logm200_up:.2f}' r'}_{-' f'{logm200_low:.2f}' r'}$',
             va='bottom', color='purple')
    ax9.text(0.01, 0.065, r'$P_\mathrm{cen} = ' f'{seeds["PCentral"][iiseed]:.2f}' r'$', va='bottom', color='purple')
    
    #ax9.text(0.01, 0.1, f'log Mstar = {wjgal['LogMstar'][iseed]:.2f}', va='bottom')
    ax9.text(0.7, 0.3, f'RA = {ra:.3f}', va='bottom', ha='right')
    ax9.text(0.7, 0.2, f'DEC = {dec:.3f}', va='bottom', ha='right')
    ax9.text(0.7, 0.1, f'z = {zred:.4f}', va='bottom', ha='right')
    
    plt.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.98, wspace=0.1, hspace=0.1)
        
    #print(f"   ... saving...")    
    plt.savefig(plot_file, dpi=300)
    
    plt.close()
