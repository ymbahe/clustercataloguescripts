import urllib
from astropy.table import Table
from astropy.cosmology import Planck18
import numpy as np
import os
import matplotlib.image as mpimg

data_dir = '/Users/ybahe/Projects/ClusterCatalogues/DATA/SDSS'
image_dir = f'{data_dir}/IMAGES/SeedImages/S3'

superseed_cat_file = f'{data_dir}/S3-10p9-SuperSeeds-Initial.dat'
#superseed_cat_file = f'{data_dir}/S2-10p55-Seeds.dat'

if not os.path.isdir(image_dir):
    os.makedirs(image_dir)

data = Table.read(superseed_cat_file, format='ascii')

for igal in range(len(data)):

    #if igal != 3200: continue
    #if igal < 277: continue
    
    zred = data['Redshift'][igal]
    ra = data['RA'][igal]
    dec = data['DEC'][igal]
    index = data['GalaxyIndex'][igal]
    iseed = data['SeedIndex'][igal]
    #iseed = igal
    
    print(f"S{iseed} [#{igal}, {index}]...")
    
    for ii, halfsize_kpc in enumerate([50, 150, 300, 1000]):

        size_arcsec = (
            Planck18.arcsec_per_kpc_proper(zred).value * halfsize_kpc * 2)
        npix = 800
        pixscale = size_arcsec / npix

        im_file = (
            f"{image_dir}/SDSS_Seed{iseed}_G{index}_{halfsize_kpc}kpc_HR.jpg")

        if os.path.isfile(im_file):
            continue
        
        #npix = int(np.rint(size_arcsec / pixscale))
        urllib.request.urlretrieve(
            f"https://www.legacysurvey.org/viewer/cutout.jpg?ra={ra}&dec={dec}&layer=ls-dr9&pixscale={pixscale}&size={npix}",
        im_file
        )

        # Check whether file is blank
        img = mpimg.imread(im_file)
        if np.min(img) == np.max(img):
            urllib.request.urlretrieve(
                f"https://www.legacysurvey.org/viewer/cutout.jpg?ra={ra}&dec={dec}&layer=sdss&pixscale={pixscale}&size={npix}",
                im_file
            )

