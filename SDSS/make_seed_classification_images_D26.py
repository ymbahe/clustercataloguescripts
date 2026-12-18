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

base_dir = '/Users/ybahe/Projects/ClusterCatalogues/DATA/SDSS'

phot_file = f'{base_dir}/PhotX.fits'
sg_file = f'{base_dir}/SpecGalSelect.fits'

islice = 3
bit = 'S3-10p9'

seed_file = f'{base_dir}/{bit}-Seeds.dat'
seedvalue_file = f'{base_dir}/{bit}-SeedValues.hdf5'
superseed_file = f'{base_dir}/{bit}-SuperSeeds-Initial.dat'

# Directory containing the (plain) input images
image_dir = f'{base_dir}/IMAGES/SeedImages/S{islice}/'

# Directory in which to store the generated overview maps
plot_dir = f'{base_dir}/IMAGES/SeedMapsV3/S{islice}/'

overwrite_existing = True

# Maximum delta-v offset for consideration, in km/s
dvmax = 1000  

# Redshift limits for acceptable galaxies. +/- 0.005 around
# seed selection range, to account for peculiar velocities.
#z_min = 0.000
#z_max = 0.055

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

    # Final step: add the current seed to each of the tagged seeds' lists.
    for iitag in ind_tag:
        if iiseed not in tags[iitag]:
            tags[iitag].append(iiseed)

print("Done generating neighbour tags.")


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

    # Skip if this is not a superseed
    if ~np.isin(iiseed, ind_superseed): continue

    #if iiseed != 3200: continue
    
    plot_file = f'{plot_dir}/Seed_S{iiseed}_G{seed_gi}.png'
    if not overwrite_existing:
        if os.path.isfile(plot_file): continue

    nct += 1
    print(nct, iiseed, seed_gi)

    # Set up figure layout
    fig = plt.figure(figsize=(20, 10))
    ax1 = plt.subplot(2, 4, 1)
    ax2 = plt.subplot(2, 4, 2)
    ax3 = plt.subplot(2, 4, 3)
    ax4 = plt.subplot(2, 4, 4)
    ax5 = plt.subplot(2, 4, 5)
    ax6 = plt.subplot(2, 4, 6)
    ax7 = plt.subplot(2, 4, 7)

    fc250 = seeds['CompletenessFraction_250kpc'][iiseed]
    fc500 = seeds['CompletenessFraction_500kpc'][iiseed]
    fc1 = seeds['CompletenessFraction_1Mpc'][iiseed]
    fc2 = seeds['CompletenessFraction_2Mpc'][iiseed]

    # Load basic data of current seed
    ra = sg['RA'][seed_gi]
    dec = sg['DEC'][seed_gi]
    zred = sg['Redshift'][seed_gi]
    zred_cosmo = sg['CosmoRedshift'][seed_gi] if 'CosmoRedshift' in sg.columns else zred

    # Full (galaxy) indices of this seed's tags
    gi_tags_seed = seeds['GalaxyIndex'][tags[iiseed]].data
    print(tags[iiseed])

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

    axes = [ax1, ax2, ax3]
    for iiplot, rcut_mpc in enumerate([5.0, 1.0, 0.3]):
            
        ax = axes[iiplot]    

        if iiplot == 0 and len(pxf) < 10000:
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

        # Work out which of the neighbour galaxies are 'tags' (i.e. potential
        # centrals of this one).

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
            if len(si_tag_out) > 0:
                ax1.text(-rcut_deg * 4.8/5, rcut_deg * 4.8/5,
                         f'{np.array(tags[iiseed])[si_tag_out]}', va='top', ha='right', fontsize=12)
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

    # -------------------
    # Velocity histograms
    # -------------------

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

    # ------
    # Images
    # ------

    img = mpimg.imread(f'{image_dir}/SDSS_Seed{iiseed}_G{seed_gi}_50kpc_HR.jpg')
    ax5.imshow(img, extent=[50, -50, -50, 50])
    ax5.set_xticks([])
    ax5.set_yticks([])
    ax5.set_xlim(50, -50)
    ax5.set_ylim(-50, 50)

    #print(f"   ... Image [1000 kpc]...")
    img = mpimg.imread(f'{image_dir}/SDSS_Seed{iiseed}_G{seed_gi}_1000kpc_HR.jpg')
    ax6.imshow(img, extent=[1, -1, -1, 1])
    ax6.set_xticks([])
    ax6.set_yticks([])
    ax6.set_xlim(1, -1)
    ax6.set_ylim(-1, 1)

    #print(f"   ... Image [300 kpc]...")
    img = mpimg.imread(f'{image_dir}/SDSS_Seed{iiseed}_G{seed_gi}_300kpc_HR.jpg')
    ax7.imshow(img, extent=[0.3, -0.3, -0.3, 0.3])
    ax7.set_xticks([])
    ax7.set_yticks([])
    ax7.set_xlim(0.3, -0.3)
    ax7.set_ylim(-0.3, 0.3)

    # In the two larger-scale images, mark photo and spec objects
    for iax, ax in enumerate([ax6, ax7]):

        lwx = 0.5 if iax == 0 else 0.5
        imsize = 1.0 if iax == 0 else 0.3

        ind_pxff = np.nonzero(
            (np.abs(pxf['DeltaRA'] / deg_per_mpc) < imsize) & (np.abs(pxf['DeltaDEC'] / deg_per_mpc) < imsize)
        )[0]
        pxff = pxf[ind_pxff]

        badzf = np.nonzero((pxff['SpecSource'] == 0) & (pxff['mr'] >= 17.6))[0]
        badz = np.nonzero((pxff['SpecSource'] == 0) & (pxff['mr'] < 17.6))[0]
        farz = np.nonzero((pxff['SpecSource'] > 0) & ((np.abs(pxff['Redshift'] - zred)) * 3e5 >= dvmax))[0]
        nearz = np.nonzero((pxff['SpecSource'] > 0) & ((np.abs(pxff['Redshift'] - zred)) * 3e5 < dvmax))[0]

        if len(badzf) < 300:
            ax.scatter(pxff['DeltaRA'][badzf] / deg_per_mpc, pxff['DeltaDEC'][badzf] / deg_per_mpc, s=50 * (iax+1),
                   edgecolor='orange', facecolor='none', linewidth=lwx, linestyle=':')
        if len(badz) < 300:
            ax.scatter(pxff['DeltaRA'][badz] / deg_per_mpc, pxff['DeltaDEC'][badz] / deg_per_mpc, s=50 * (iax+1),
                   edgecolor='red', facecolor='none', linewidth=lwx, linestyle=':')
        if len(farz) < 300:
            ax.scatter(pxff['DeltaRA'][farz] / deg_per_mpc, pxff['DeltaDEC'][farz] / deg_per_mpc, s=50 * (iax+1),
                   edgecolor='cyan', facecolor='none', linewidth=lwx, linestyle=':')
        if len(nearz) < 300:
            ax.scatter(pxff['DeltaRA'][nearz] / deg_per_mpc, pxff['DeltaDEC'][nearz] / deg_per_mpc, s=50 * (iax+1),
                   edgecolor='white', facecolor='none', linewidth=lwx, linestyle=':')

        """        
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
        """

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

    ax9.text(0.01, 0.3, r'$\log_{10}\, M_\mathrm{star} = ' f'{sg['LogMstar'][seed_gi]:.2f}' r'$', va='bottom')

    logm200 = seeds['LogMass50'][iiseed]
    logm200_up = seeds['LogMass84'][iiseed] - logm200
    logm200_low = logm200 - seeds['LogMass16'][iiseed]
    ax9.text(0.01, 0.14, r'$\log_{10}\, M_\mathrm{200c} = ' f'{logm200:.2f}' r'^{+' f'{logm200_up:.2f}' r'}_{-' f'{logm200_low:.2f}' r'}$',
             va='bottom', color='purple')
    ax9.text(0.01, 0.065, r'$P_\mathrm{cen} = ' f'{seeds["PCentral"][iiseed]:.2f}' r'$', va='bottom', color='purple')
    
    ax9.text(0.7, 0.3, f'RA = {ra:.3f}', va='bottom', ha='right')
    ax9.text(0.7, 0.2, f'DEC = {dec:.3f}', va='bottom', ha='right')
    ax9.text(0.7, 0.1, f'z = {zred:.4f}', va='bottom', ha='right')
    
    ax9.text(0.95, 0.3, f'{fc250:.3f}', va='bottom', ha='right', fontsize=7)
    ax9.text(0.95, 0.226, f'{fc500:.3f}', va='bottom', ha='right', fontsize=8)
    ax9.text(0.95, 0.163, f'{fc1:.3f}', va='bottom', ha='right', fontsize=9)
    ax9.text(0.95, 0.1, f'{fc2:.3f}', va='bottom', ha='right', fontsize=10)


    plt.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.98, wspace=0.1, hspace=0.1)
        
    plt.savefig(plot_file, dpi=300)
    
    plt.close()
