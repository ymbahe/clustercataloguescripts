"""Make the images of xseed candidates with galaxies and seeds marked."""

import numpy as np
from astropy.table import Table
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import os

data_dir = '/Users/ybahe/Projects/ColibreSatelliteQuenching/DATA/SDSS'
image_dir = f'{data_dir}/IMAGES/XSeedCandidateImages_0'

cat_file = f'{data_dir}/XseedCandidates_0.dat'
seed_file = f'{data_dir}/WBJ0-10p0-Seeds.dat'
gal_file = f'{data_dir}/WiscLowzGalaxies_Jan26_z0p00-0p025-M10p0.dat'

cat = Table.read(cat_file, format='ascii')
seeds = Table.read(seed_file, format='ascii')
gal = Table.read(gal_file, format='ascii')

output_dir = image_dir + '/Annotated'
if not os.path.isdir(output_dir):
    os.makedirs(output_dir)

for ii in range(len(cat)):

    ra = cat['RA'][ii]
    dec = cat['DEC'][ii]
    
    img = mpimg.imread(f'{image_dir}/Candidate{ii}.jpg')
    if os.path.isfile(output_dir + f'/Candidate{ii}.png'):
    	continue

    fig = plt.figure(figsize=(5, 5))
    ax = plt.gca()

    ccol = 'cyan' if cat['Source'][ii] == 'Yang' else 'magenta'
    
    ax.imshow(img, extent=[20, -20, -20, 20])
    ax.scatter(0, 0, marker='H', s=30, edgecolor=ccol, facecolor='none',
               linewidth=0.5, linestyle=':')

    dra = (seeds['RA'] - ra) * np.cos(dec * np.pi/180)
    ddec = seeds['DEC'] - dec
    
    wdra = (gal['RA'] - ra) * np.cos(dec * np.pi/180)
    wddec = gal['DEC'] - dec
    
    ind_pwj = np.nonzero((np.abs(wdra) < 1/3) & (np.abs(wddec) < 1/3))[0]
    ax.scatter(wdra[ind_pwj] * 60, wddec[ind_pwj] * 60, edgecolor='white', facecolor='none', linewidth=0.5, marker='o',
              linestyle=':', alpha=0.5)
    
    ind_pseed = np.nonzero((np.abs(dra) < 1/3) & (np.abs(ddec) < 1/3))[0]
    ax.scatter(dra[ind_pseed] * 60, ddec[ind_pseed] * 60, edgecolor='orange', facecolor='none', linewidth=0.75)
    
    ax.text(19, 19, ii, va='top', color='white')
    plt.subplots_adjust(left=0, right=1, bottom=0, top=1)
    plt.savefig(output_dir + f'/Candidate{ii}.png', dpi=300)
    plt.close()
