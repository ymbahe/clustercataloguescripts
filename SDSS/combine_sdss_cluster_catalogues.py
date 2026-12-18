"""Combine individual (slice) redshift catalogues to a final catalogue.

Based on the first part of `SDSS-clusters-analysis_Apr2026.ipynb`.
"""

import numpy as np
from astropy.table import Table, vstack
from tools import load_hdf5

# Base data directory
data_dir = '/Users/ybahe/Projects/ClusterCatalogues/DATA/SDSS/'
output_file = 'CombinedClusterCatalogue_Dec26.csv'

# Load the partial cluster catalogues for individual slices
print(f"Loading partial catalogues...")
ccat_0 = Table.read(
	f'{data_dir}/S0-9p8-ClusterCatalogue.dat', format='ascii')
ccat_1 = Table.read(
	f'{data_dir}/S1-10p2-ClusterCatalogue.dat', format='ascii')
ccat_2 = Table.read(
	f'{data_dir}/S2-10p55-ClusterCatalogue.dat', format='ascii')
ccat_3 = Table.read(
	f'{data_dir}/S3-10p9-ClusterCatalogue.dat', format='ascii')

print(f'S0: {len(ccat_0)} haloes')
print(f'S1: {len(ccat_1)} haloes')
print(f'S2: {len(ccat_2)} haloes')
print(f'S3: {len(ccat_3)} haloes')

# Write a Legacy Survey catalogue, split by slices
print(f"Write slice-separated Legacy Survey catalogues...")
with open(f'{data_dir}/CCAT-SLICES.dat.ls', 'w') as o:
    o.write('RA, DEC, NAME, COLOR, RADIUS\n')
    for ii in range(len(ccat_0)):
        text = f"{ccat_0['RA'][ii]}, {ccat_0['DEC'][ii]}, 0/{ii} [{ccat_0['LogMass50'][ii]:.2f}/{ccat_0['Redshift'][ii]:.3f}], Orange, 10.0\n"
        o.write(text)
    for ii in range(len(ccat_1)):
        text = f"{ccat_1['RA'][ii]}, {ccat_1['DEC'][ii]}, 1/{ii}, Red, 13.0\n"
        o.write(text)
    for ii in range(len(ccat_2)):
        text = f"{ccat_2['RA'][ii]}, {ccat_2['DEC'][ii]}, 2/{ii}, Purple, 16.0\n"
        o.write(text)
    for ii in range(len(ccat_3)):
        text = f"{ccat_3['RA'][ii]}, {ccat_3['DEC'][ii]}, 3/{ii}, Blue, 19.0\n"
        o.write(text)

# Combine the slices
print(f"Combine individual slices for final catalogue...")
ccat = vstack((ccat_0, ccat_1, ccat_2, ccat_3))
start_0 = 0
start_1 = len(ccat_0)
start_2 = start_1 + len(ccat_1)
start_3 = start_2 + len(ccat_2)
ccat['Slice'] = np.zeros(len(ccat), dtype=int) - 1
ccat['Slice'][start_0 : start_1] = 0
ccat['Slice'][start_1 : start_2] = 1
ccat['Slice'][start_2 : start_3] = 2
ccat['Slice'][start_3 : ] = 3
ccat['PartialIndex'] = np.zeros(len(ccat), dtype=int) - 1
ccat['PartialIndex'][:start_1] = np.arange(start_1)
ccat['PartialIndex'][start_1:start_2] = np.arange(len(ccat_1))
ccat['PartialIndex'][start_2:start_3] = np.arange(len(ccat_2))
ccat['PartialIndex'][start_3:] = np.arange(len(ccat_3))

# Sort the catalogue by RA
sorter = np.argsort(ccat['RA'])
ccat = ccat[sorter]
ccat['Index'] = np.arange(len(ccat))

# Re-order the columns within the catalogue
ccat = ccat[['Index', 'Name', 'RA', 'DEC', 'Redshift', 'CenFlag', 'LogMass16',
             'LogMass50', 'LogMass84', 'PCentral',
             'Slice', 'PartialIndex', 'SeedIndex', 'Structure']]

# Write the output
print(f"Write output catalogue with {len(ccat)} members...")
ccat.write(output_file, format='csv', overwrite=True)

# Write a Legacy Survey catalogue for everything together (final catalogue)
print(f"Write Legacy Survey catalogue for full set...")
with open(f'{data_dir}/CCAT.dat.ls', 'w') as o:
    o.write('RA, DEC, NAME, COLOR, RADIUS\n')
    for ii in range(len(ccat)):
        name = (f'{ii}' if ccat[ii]['Name'] == '-'
        	    else f'{ii} [{ccat[ii]['Name']}]')
        text = (f"{ccat['RA'][ii]}, {ccat['DEC'][ii]}, "
        	    f"{name} - {ccat[ii]['LogMass50']:.2f}/"
        	    f"{ccat[ii]['Redshift']:.3f}, Green, 10.0\n")
        o.write(text)

# Write the catalogue as a LaTeX table. To include the ID and Mstar of the
# central galaxy, read the seed data as well
seeds_0 = Table.read(f'{data_dir}/S0-9p8-Seeds.dat', format='ascii')
seeds_1 = Table.read(f'{data_dir}/S1-10p2-Seeds.dat', format='ascii')
seeds_2 = Table.read(f'{data_dir}/S2-10p55-Seeds.dat', format='ascii')
seeds_3 = Table.read(f'{data_dir}/S3-10p9-Seeds.dat', format='ascii')
seeds = [seeds_0, seeds_1, seeds_2, seeds_3]

ccat['CenGalID'] = np.zeros(len(ccat), dtype=int) - 1
ccat['MstarCen'] = np.zeros(len(ccat)) - 1
for islice in range(4):
    ii = np.nonzero(ccat['Slice'] == islice)[0]
    ccat['CenGalID'][ii] = seeds[islice]['objid'][ccat['SeedIndex'][ii]]
    ccat['MstarCen'][ii] = seeds[islice]['LogMstar'][ccat['SeedIndex'][ii]]

with open(f'{data_dir}/Tab2X-Dec2026.txt', 'w') as o:
    for ii in range(len(ccat)):
        text = (
            f"{ccat['Index'][ii]} & {ccat['RA'][ii]:.4f} & "
            f"{ccat['DEC'][ii]:.4f} & "
            f"{ccat['Redshift'][ii]:.3f} & {ccat['LogMass50'][ii]:.2f} & "
            f"{ccat['LogMass16'][ii]:.2f} & {ccat['LogMass84'][ii]:.2f} & "
            f"{ccat['CenFlag'][ii]} & {ccat['PCentral'][ii]:.2f} & "
            f"{ccat['CenGalID'][ii]} & "
            f"{ccat['MstarCen'][ii]:.2f} & {ccat['Name'][ii]} \n"
        )
        o.write(text)

print(f"Done!")