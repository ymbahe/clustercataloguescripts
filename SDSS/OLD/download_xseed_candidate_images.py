import urllib
from astropy.table import Table
from astropy.cosmology import Planck18
import numpy as np
import os

cat_file = '/Users/ybahe/Projects/ColibreSatelliteQuenching/DATA/SDSS/XseedCandidates_0.dat'
image_dir = '/Users/ybahe/Projects/ColibreSatelliteQuenching/DATA/SDSS/IMAGES/XSeedCandidateImages_0'

if not os.path.isdir(image_dir):
    os.makedirs(image_dir)

data = Table.read(cat_file, format='ascii')

for igal in range(len(data)):
    
    #zred = data['Redshift'][igal]
    ra = data['RA'][igal]
    dec = data['DEC'][igal]
    #index = data['Index'][igal]
    #iseed = data['SeedIndex'][igal]

    print(f"#{igal}...")
    
    for ii, halfsize_arcmin in enumerate([20.0]):

        size_arcsec = halfsize_arcmin * 2 * 60
        npix = 1500
        pixscale = size_arcsec / npix

        im_file = (
            f"{image_dir}/Candidate{igal}.jpg")
        if os.path.isfile(im_file):
            continue
        
        #npix = int(np.rint(size_arcsec / pixscale))
        urllib.request.urlretrieve(
            f"https://www.legacysurvey.org/viewer/cutout.jpg?ra={ra}&dec={dec}&layer=ls-dr9&pixscale={pixscale}&size={npix}",
        im_file
        )

