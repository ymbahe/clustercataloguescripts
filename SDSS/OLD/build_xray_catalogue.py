"""Assemble the joint X-ray cluster catalogue."""

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.coordinates import SkyCoord, search_around_sky
from astropy import units as u

from pdb import set_trace

data_dir = '/Users/ybahe/Projects/ColibreSatelliteQuenching/DATA/Xray'

mcxc_file = f'{data_dir}/MCXC-Extract.dat'
xbacs_file = f'{data_dir}/XBACS_table34.dat'
bcs_file = f'{data_dir}/ROSAT_BCS.dat'
ebcs_file = f'{data_dir}/ROSAT_eBCS.dat'
erass_file = f'{data_dir}/erass1cl_primary_v3.2.fits'

output_file = f'{data_dir}/XrayClustersCombined_Apr26_z0p005-0p105.dat'

z_min = 0.005
z_max = 0.105

# ============================================================

def load(file):
    hdul = fits.open(file)
    return hdul[1].data


# ------ 0. MCXC -------

mcxc = Table.read(mcxc_file, format='ascii')
print(f"Finished parsing MCXC catalogue, read {len(mcxc)} entries.")
ind_grp = np.nonzero(
	((mcxc['Redshift'] > z_min) & (mcxc['Redshift'] < z_max))
	| (mcxc['Redshift'] < 0)
)[0]
print(f"... out of which {len(ind_grp)} are in the desired redshift range.")
mcxc = mcxc[ind_grp]
n_mcxc = len(mcxc)

ind_mcxc_noname = np.nonzero(np.ma.getmaskarray(mcxc['Name']))[0]
mcxc['Name'][ind_mcxc_noname] = '-'

# ------ 1. XBACS -------

# Load input data
with open(xbacs_file) as f:
    lines = [line for line in f]
nlines = len(lines)

# Set up structured data table
xbacs = Table()
xbacs['Abell'] = np.zeros(nlines, dtype='S6')
xbacs['RA'] = np.zeros(nlines)
xbacs['DEC'] = np.zeros(nlines)
xbacs['Redshift'] = np.zeros(nlines) - 1

# Parse individual lines...
for ii, line in enumerate(lines):

	# Cluster name. Character 10, if non-empty, is a coda so add that too.
    xbacs['Abell'][ii] = line[6:10]
    if line[10] != ' ':
        xbacs['Abell'][ii] = xbacs['Abell'][ii] + line[10]
    xbacs['Abell'][ii] = 'A' + xbacs['Abell'][ii].replace(' ', '')

    # Extract and convert RA
    ra_hr = int(line[109:111])
    ra_min = int(line[111:113])
    ra_sec = float(line[113:117])
    xbacs['RA'][ii] = 15 * (ra_hr + ra_min / 60 + ra_sec / 3600)

    # Extract and convert DEC. This is already in degrees (not hours),
    # but can be negative so have to account for that.
    dec_ideg = int(line[118:120])
    dec_min = int(line[120:122])
    dec_sec = int(line[122:124])
    dec_deg = dec_ideg + dec_min / 60 + dec_sec / 3600
    if line[117] == '-':
        dec_deg *= -1
    xbacs['DEC'][ii] = dec_deg

    # Redshift is not present for all clusters
    if line[69] != ' ':
        xbacs['Redshift'][ii] = line[65:70]

print(f"Finished parsing XBACS catalogue, read {len(xbacs)} entries.")
ind_grp = np.nonzero(
	((xbacs['Redshift'] > z_min) & (xbacs['Redshift'] < z_max))
	| (xbacs['Redshift'] < 0)
)[0]
print(f"... out of which {len(ind_grp)} are in the desired redshift range.")
xbacs = xbacs[ind_grp]
n_xbacs = len(xbacs)

# ------- 2. (e)BCS ---------------

def load_bcs_data(file_name):

	# Load input lines
	with open(file_name) as f:
	    lines = [line for line in f]
	nlines = len(lines)

	# Set up structured data table
	bcs = Table()
	bcs['RA'] = np.zeros(nlines-1)
	bcs['DEC'] = np.zeros(nlines-1)
	bcs['Redshift'] = np.zeros(nlines-1) - 1
	bcs['Name'] = np.zeros(nlines-1, dtype='S20')

	# Parse individual lines. The first is a header, so skip it.
	for iline in range(1, nlines):
	    elements = lines[iline].split(' ')

		# Go through each element and pick out the ones we need    
	    ii = -1
	    for el in elements:
	        if el not in ['', '\t']:
	            ii += 1
	            if ii == 2:
	                bcs['RA'][iline-1] = float(el)
	            if ii == 3:
	                bcs['DEC'][iline-1] = float(el)
	            if ii == 11:
	                bcs['Redshift'][iline-1] = float(el)
	            if ii == 1:
	                bcs['Name'][iline-1] = el

	print(f"Finished parsing '{file_name}', read {len(bcs)} entries.")

	ind_grp = np.nonzero(
		((bcs['Redshift'] > z_min) & (bcs['Redshift'] < z_max))
		| (bcs['Redshift'] < 0)
	)[0]
	print(f"... out of which {len(ind_grp)} are in the desired redshift range.")

	return bcs[ind_grp]

bcs = load_bcs_data(bcs_file)
ebcs = load_bcs_data(ebcs_file)
n_bcs = len(bcs)
n_ebcs = len(ebcs)

# -------- 3. eROSITA ------------

# Here we have a standard FITS file, so no silly ASCII twists...
erass = load(erass_file)

ind_erass_grp = np.nonzero(
	#(erass['M500_L'] > 1) &
	(erass['BEST_Z'] > z_min) & (erass['BEST_Z'] < z_max))[0]
n_erass = len(ind_erass_grp)

print(f"Found {len(ind_erass_grp)} eRASS1 groups in redshift range.")

# --------------------------------------------------------

# Combine all five catalogues. We concatenate them first, and then sort out 
# duplicates in a second step.

n_tot = n_mcxc + n_xbacs + n_bcs + n_ebcs + n_erass
print(f"Including duplicates, there are {n_tot} X-ray sources.")

xray = Table()
xray['Name'] = np.zeros(n_tot, dtype='S20')
xray['RA'] = np.zeros(n_tot)
xray['DEC'] = np.zeros(n_tot)
xray['Redshift'] = np.zeros(n_tot)
xray['Source'] = np.zeros(n_tot, dtype='S10')

# Fill in MCXC
istart = 0
iend = n_mcxc
xray['Name'][istart : iend] = mcxc['Name']
xray['RA'][istart : iend] = mcxc['RA']
xray['DEC'][istart : iend] = mcxc['DEC']
xray['Redshift'][istart : iend] = mcxc['Redshift']
xray['Source'][istart : iend] = 'MCXC'

# Fill in XBACS
istart = iend
iend = istart + n_xbacs
xray['Name'][istart : iend] = xbacs['Abell']
xray['RA'][istart : iend] = xbacs['RA']
xray['DEC'][istart : iend] = xbacs['DEC']
xray['Redshift'][istart : iend] = xbacs['Redshift']
xray['Source'][istart : iend] = 'XBACS'

# Fill in BCS
istart = iend
iend = istart + n_bcs
xray['Name'][istart : iend] = bcs['Name']
xray['RA'][istart : iend] = bcs['RA']
xray['DEC'][istart : iend] = bcs['DEC']
xray['Redshift'][istart : iend] = bcs['Redshift']
xray['Source'][istart : iend] = 'BCS'

# Fill in eBCS
istart = iend
iend = istart + n_ebcs
xray['Name'][istart : iend] = ebcs['Name']
xray['RA'][istart : iend] = ebcs['RA']
xray['DEC'][istart : iend] = ebcs['DEC']
xray['Redshift'][istart : iend] = ebcs['Redshift']
xray['Source'][istart : iend] = 'eBCS'

# Finally, fill in eRASS
xray['Name'][iend:] = [f'eR-{_ie} ' for _ie in ind_erass_grp]
xray['RA'][iend:] = erass['RA'][ind_erass_grp]
xray['DEC'][iend:] = erass['DEC'][ind_erass_grp]
xray['Redshift'][iend:] = erass['BEST_Z'][ind_erass_grp]
xray['Source'][iend:] = 'eRosita'

# ------------ Find and exclude duplicates ---------------------

# Search for pairs within 10 arcmin (regardless of redshift).
# We only consider the entry with the higher index as duplicate (each pair
# appears twice), and only where both are not from the same source catalogue.
c_x = SkyCoord(ra=xray['RA'] * u.deg, dec=xray['DEC'] * u.deg)
cxx = search_around_sky(c_x, c_x, 10 * u.arcmin)
ind_dupl = np.nonzero(
	(cxx[0] > cxx[1])
	& (xray['Source'][cxx[0]] != xray['Source'][cxx[1]])
)[0]
print(f"Found {len(ind_dupl)} duplicates in X-ray catalogue.")

print(f"List of identified duplicates:")
for iix in ind_dupl:
    print(
    	cxx[0][iix], cxx[1][iix],
    	xray['Name'][cxx[0][iix]], xray['Name'][cxx[1][iix]],
    	cxx[2][iix].to_value(u.arcmin)
    )

# Keep those entries that are *not* on the list of duplicates
ind_keep = np.nonzero(~np.isin(np.arange(n_tot), cxx[0][ind_dupl]))[0]

print(f"There are {len(ind_keep)} unique sources in combined catalogue.")
xray = xray[ind_keep]
xray.write(output_file, format='ascii', overwrite=True)

print(f"Write LegacySurvey catalogue...")

with open(output_file + '.ls', 'w') as o:
    o.write('RA, DEC, NAME\n')
    for ii, i in enumerate(xray['Name']):
        iname = i.replace(',', '/')
        text = f"{xray['RA'][ii]}, {xray['DEC'][ii]}, {iname} / {xray['Redshift'][ii]:.3f} / {xray['Source'][ii]}\n"
        o.write(text) 
