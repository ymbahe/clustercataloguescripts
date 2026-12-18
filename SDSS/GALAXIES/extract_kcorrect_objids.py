"""Extract the ObjIDs for DR7/DR19 objects, for kcorrect photometry extract.

Extracted from `SDSS-build-spec-sample_March26.ipynb`.
"""

from astropy.table import Table
import numpy as np

# Set the data directory and input file
data_dir = '/Users/ybahe/Projects/ClusterCatalogues/DATA/SDSS/'
specmaster_file = 'SpecMaster_D26.fits'

# Load the input SpecMaster catalogue
specmaster = Table.read(f'{data_dir}/{specmaster_file}', format='fits')

specmaster_objid19 = Table()
ind_in_19 = np.nonzero(specmaster['OriginDR'] == 19)[0]
specmaster_objid19['ObjID'] = specmaster['objid'][ind_in_19]
specmaster_objid19['SMID'] = ind_in_19
specmaster_objid19.write(
	f'{data_dir}/SpecMasterCatalogue_ObjIDOnly_DR19.dat',
	format='ascii', overwrite=True
)

specmaster_objid7 = Table()
ind_in_7 = np.nonzero(specmaster['DR7ObjID'] >= 0)[0]
specmaster_objid7['ObjID'] = specmaster['DR7ObjID'][ind_in_7]
specmaster_objid7['SMID'] = ind_in_7
specmaster_objid7.write(
	f'{data_dir}/SpecMasterCatalogue_ObjIDOnly_DR7.dat',
	format='ascii', overwrite=True
)

print(f"Done!")
