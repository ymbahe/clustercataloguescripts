"""Build the final SDSS spectroscopic catalogue.

Assign fiducial masses following visual inspection, and make the final
selection in redshift and stellar mass.

Extracted from `SDSS-build-spec-sample_March26.ipynb`.
"""

import numpy as np
from astropy.table import Table

from pdb import set_trace

data_dir = '/Users/ybahe/Projects/ClusterCatalogues/DATA/SDSS/'
vis_dir = f'{data_dir}/VisualClassificationsMstar'

specgal_file = 'SpecGalCatalogueBasic_D26.fits'
output_file = 'SpecGalSelect_D26.fits'

# Read the preliminary SpecGal catalogue, produced by 
# `compile_sdss_stellar_masses.py`.
specgal = Table.read(f'{data_dir}/{specgal_file}', format='fits')

# Read in all the various results files from the visual classifications
vclass_mdm = Table.read(
	f'{vis_dir}/ModMassRecheck_Apr2026_VisualClassification.dat', format='ascii')
print(f"Read {len(vclass_mdm)} MDM results")

vclass_dma = Table.read(
	f'{vis_dir}/MassRecheck_Apr2026_VisualClassification.dat', format='ascii')
print(f"Read {len(vclass_dma)} DM_A results")

vclass_dmb = Table.read(
	f'{vis_dir}/MassRecheck_Apr2026B_VisualClassification.dat', format='ascii')
print(f"Read {len(vclass_dmb)} DM_B results")

vclass_close = Table.read(
	f'{vis_dir}/ClosePairCheck_Apr2026_VisualClassification.dat', format='ascii')
print(f"Read {len(vclass_close)} close pair results")

vclass_close_x = Table.read(
	f'{vis_dir}/ClosePairs_ExtraVisualInfo.dat', format='ascii')
print(f"Read {len(vclass_close)} extra info for close pairs")

vclass_single = Table.read(
	f'{vis_dir}/SingleGalaxies_VisualClassification.dat', format='ascii')
print(f"Read {len(vclass_single)} single galaxy results")

vclass_trimmed = Table.read(
	f'{vis_dir}/TrimmedGalaxies_Visual_WithExtra_D26.dat', format='ascii')
print(f"Read {len(vclass_trimmed)} results for trimmed galaxies")

vclass_other = Table.read(
	f'{vis_dir}/OtherGalaxies_VisualClassification.dat', format='ascii')
print(f"Read {len(vclass_other)} results for other galaxies.")

# Need to set up a translation table between old and new indices. See 
# `SDSS-galaxies-VisualMstarInspection.ipynb` for more explanation.
specgal_trimmed = Table.read(f'{data_dir}/SpecGalCatalogue_OldTrimmed.fits', format='fits')
ind_trimmed = np.nonzero(~np.isin(specgal['objid'], specgal_trimmed['objid']))[0]
print("Number of trimmed galaxies:", len(ind_trimmed))

sorter_ot = np.argsort(specgal_trimmed['objid'])
sorter_new = np.argsort(specgal['objid'])

idx_guess = np.searchsorted(specgal['objid'], specgal_trimmed['objid'], sorter=sorter_new)
ind_good = np.nonzero(specgal['objid'][sorter_new[idx_guess]] == specgal_trimmed['objid'])
idx_in_new = np.zeros(len(specgal_trimmed), dtype=int) - 1
idx_in_new[ind_good] = sorter_new[idx_guess[ind_good]]

max_objid_offset = np.max(np.abs(specgal_trimmed['objid'] - specgal['objid'][idx_in_new]))
min_idx_in_new = np.min(idx_in_new)
print(f"Check: max ObjID offset is {max_objid_offset}")
print(f"Check: min idx_in_new is {min_idx_in_new}")
if max_objid_offset > 0 or min_idx_in_new < 0:
	raise ValueError("Inconsistent values in matching!")

# Set up three new fields to record the status of mass checks,
# checks for artificial nature, and manual stellar mass assignment
specgal['FlagMassCheck'] = np.zeros(len(specgal), dtype=int) - 1
specgal['FlagArtefactCheck'] = np.zeros(len(specgal), dtype=int) - 1
specgal['LogMstarMan'] = np.zeros(len(specgal)) - 1

# -- "A" part of discrepant masses (using older SpecGal version) --

sg_mca = idx_in_new[vclass_dma['GalaxyIndex']]
print(np.count_nonzero(specgal['FlagMassCheck'][sg_mca] >= 0))
ind_xcl = np.nonzero(vclass_dma['Problem'] == 1)[0]
print(f"DMA: {len(ind_xcl)} entries to be excluded.")

vclass_dma['MassType'][ind_xcl] = 10
specgal['FlagMassCheck'][sg_mca] = vclass_dma['MassType']
specgal['Redshift'][sg_mca[ind_xcl]] = -10
ind_man = np.nonzero(vclass_dma['MassType'] == 4)[0]
print(f"DMA: {len(ind_man)} entries with manual masses.")
specgal['LogMstarMan'][sg_mca[ind_man]] = vclass_dma['M_Other'][ind_man]

# -- "B" part of discrepant masses (using newer SpecGal version) --

# This is not quite the latest one, but the only difference *should* be
# additional objects at the end. Best to verify it though!
cat_dmb = Table.read(f'{vis_dir}/MassRecheck_Apr2026B.dat', format='ascii')
maxdiff = np.abs(
	(specgal['objid'][vclass_dmb['GalaxyIndex']] - cat_dmb['ObjID'])).max()
if maxdiff > 0:
	raise ValueError("Inconsistent ObjIDs encountered!")

sg_mcb = vclass_dmb['GalaxyIndex']
print(np.count_nonzero(specgal['FlagMassCheck'][sg_mcb] >= 0))
ind_xcl = np.nonzero(vclass_dmb['Problem'] == 1)[0]
print(f"DMB: {len(ind_xcl)} entries to be excluded.")

vclass_dmb['MassType'][ind_xcl] = 10
specgal['FlagMassCheck'][sg_mcb] = vclass_dmb['MassType']
specgal['Redshift'][sg_mcb[ind_xcl]] = -10
ind_man = np.nonzero(vclass_dmb['MassType'] == 4)[0]
print(f"DMB: {len(ind_man)} entries with manual masses.")
specgal['LogMstarMan'][sg_mcb[ind_man]] = vclass_dmb['M_Other'][ind_man]

# -- Moderately discrepant masses (using newer SpecGal, like B-part above) --

sg_mdm = vclass_mdm['GalaxyIndex']
print(np.count_nonzero(specgal['FlagMassCheck'][sg_mdm] >= 0))
ind_xcl = np.nonzero(vclass_mdm['Problem'] > 0)[0]
print(f"MDM: {len(ind_xcl)} entries to be excluded.")

vclass_mdm['MassType'][ind_xcl] = 10
specgal['FlagMassCheck'][sg_mdm] = vclass_mdm['MassType']
specgal['Redshift'][sg_mdm[ind_xcl]] = -10
ind_man = np.nonzero(vclass_mdm['MassType'] == 4)[0]
print(f"MDM: {len(ind_man)} entries with manual masses.")
specgal['LogMstarMan'][sg_mdm[ind_man]] = vclass_mdm['M_Other'][ind_man]

# -- Galaxies from "trimmed" catalogue (using current SpecGal) --
sg_tri = vclass_trimmed['GalaxyIndex']
print(np.count_nonzero(specgal['FlagMassCheck'][sg_tri] > 0))
ind_xcl = np.nonzero(vclass_trimmed['Problem'] > 0)[0]
print(f"TRI: {len(ind_xcl)} entries to be excluded.")

vclass_trimmed['MassType'][ind_xcl] = 10
specgal['FlagMassCheck'][sg_tri] = vclass_trimmed['MassType']
specgal['Redshift'][sg_tri[ind_xcl]] = -10
ind_man = np.nonzero(vclass_trimmed['MassType'] == 4)[0]
print(f"TRI: {len(ind_man)} entries with manual masses.")
specgal['LogMstarMan'][sg_tri[ind_man]] = vclass_trimmed['M_Other'][ind_man]

# -- Single-mass galaxies  --
# This is using the old SpecGal catalogue again, so need to translate the
# indices to the current one. Recording was done manually here, so don't have
# the actual SGIndices directly from the record file. Get them from the
# sub-catalogue. `vclass_single['Index']` refers to the entry in that sub-catalogue.
cat_single = Table.read(f'{vis_dir}/MassRecheckSingles_Apr2026.dat', format='ascii')
sg_sing = idx_in_new[cat_single['SGIndex']]
print(np.count_nonzero(specgal['FlagMassCheck'][sg_sing] > 0))

# Record 'has been checked' with code 9 here, as this could mean both KC19C or KC7C
specgal['FlagMassCheck'][sg_sing] = 9

# Process to-be-excluded galaxies
sind_xcl = np.nonzero(vclass_single['Mass'] == 0)[0]
ind_xcl = vclass_single['Index'][sind_xcl]
print(f"SING: {len(ind_xcl)} entries to be excluded.")
specgal['FlagMassCheck'][sg_sing[ind_xcl]] = 10
specgal['Redshift'][sg_sing[ind_xcl]] = -10

# Process galaxies with manual masses
sind_man = np.nonzero(vclass_single['Mass'] > 0)[0]
ind_man = vclass_single['Index'][sind_man]
print(f"SING: {len(ind_man)} entries with manual masses.")
specgal['LogMstarMan'][sg_sing[ind_man]] = vclass_single['Mass'][sind_man]
specgal['FlagMassCheck'][sg_sing[ind_man]] = 4

# -- Other manually reassigned galaxies --

sind_man_other = np.nonzero(vclass_other['Mass'] > 0)[0]
ind_man_other = vclass_other['Index'][sind_man_other]
print(f"OTH: {len(ind_man_other)} entries with manual masses.")
specgal['LogMstarMan'][ind_man_other] = vclass_other['Mass'][sind_man_other]
specgal['FlagMassCheck'][ind_man_other] = 4

# -- Galaxies with a close neighbour --

# Again recorded in old indices, so need to translate. The results here come in
# two parts: the first with the 'problem' records, and a second with mass
# re-assignments (vclass_close_x).

sg_close = idx_in_new[vclass_close['GalaxyIndex']]
print(np.count_nonzero(specgal['FlagArtefactCheck'][sg_close] > 0))
specgal['FlagArtefactCheck'][sg_close] = 0

ind_xcl = np.nonzero(vclass_close['Problem'] > 0)[0]
print(f"CLOSE: {len(ind_xcl)} entries to be excluded.")
specgal['FlagArtefactCheck'][sg_close[ind_xcl]] = 1
specgal['Redshift'][sg_close[ind_xcl]] = -10

sg_closex = idx_in_new[vclass_close_x['GalaxyIndex']]

# Because this category is not disjoint from the previous ones, there will be
# cases flagged for mass re-assignment that have already been flagged
# previously. Need to make sure that these are consistent.

ind_repeat = np.nonzero(specgal['FlagMassCheck'][sg_closex] > 0)[0]
print("Number of galaxies that are in vclass_close_x and already have a "
	  "completed mass check:", len(ind_repeat))

ind_repeat_different = np.nonzero(
    vclass_close_x['MassType'][ind_repeat].data != specgal['FlagMassCheck'][sg_closex[ind_repeat]].data)[0]
print(f"There are {len(ind_repeat_different)} repeats with different outcome [should be 12]:")
for ix in ind_repeat_different:
    sgi = sg_closex[ind_repeat[ix]]
    sgio = vclass_close_x['GalaxyIndex'][ind_repeat[ix]]
    print(sgio, sgi, specgal['FlagMassCheck'][sg_closex[ind_repeat[ix]]], vclass_close_x['MassType'][ind_repeat[ix]])

# Inspection has shown that these 12 are fine.

ind_xcl = np.nonzero(vclass_close_x['MassType'] == 10)[0]
print(f"CLOSE-X: {len(ind_xcl)} entries to be excluded.")
specgal['Redshift'][sg_closex[ind_xcl]] = -10

# A second possibility is that a galaxy was flagged for manual re-assignment
# twice, but with different resulting masses. Check these cases.

ind_repeat_manual = np.nonzero(
    (vclass_close_x['MassType'][ind_repeat].data == 4)
    & (specgal['FlagMassCheck'][sg_closex[ind_repeat]].data == 4)
)[0]

print(f"There are {len(ind_repeat_manual)} repeatedly manually assigned cases. "
	  f"Fine if there are 4 with discrepant masses (fine to take default here).")
for ix in ind_repeat_manual:
    sgi = sg_closex[ind_repeat[ix]]
    sgio = vclass_close_x['GalaxyIndex'][ind_repeat[ix]]
    m_rec = specgal['LogMstarMan'][sgi]
    m_close = vclass_close_x['Mass'][ind_repeat[ix]]
    print(
    	sgio, sgi, specgal['FlagMassCheck'][sg_closex[ind_repeat[ix]]],
    	vclass_close_x['MassType'][ind_repeat[ix]], m_rec, m_close
    )

# Incorporate the close-pair results
specgal['FlagMassCheck'][sg_closex] = vclass_close_x['MassType']

sind_man = np.nonzero(vclass_close_x['MassType'] == 4)[0]
ind_man = vclass_close_x['GalaxyIndex'][sind_man]
print(f"TRI: {len(sind_man)} entries with manual masses.")

ssind_update = np.nonzero(~np.isin(sind_man, ind_repeat[ind_repeat_manual]))[0]
ssind_noupdate = np.nonzero(np.isin(sind_man, ind_repeat[ind_repeat_manual]))[0]
specgal['LogMstarMan'][sg_closex[sind_man[ssind_update]]] = vclass_close_x['Mass'][sind_man[ssind_update]]

# One galaxy should have been caught above and has a visually re-assigned mass
if 418346 not in sg_closex[ind_repeat[ind_repeat_manual]]:
	raise ValueError("Galaxy 418346 lost?")
specgal['LogMstarMan'][418346] = 10.85


# ======= Assign fiducial stellar masses ===========

# Start with FSF - to give it maximum chance to be overridden...
specgal['LogMstar'] = np.copy(specgal['LogMstarFSF'])

# Override with KC7C where valid
ind = np.nonzero((specgal['LogMstarKC7C'] * 0 == 0) & (specgal['LogMstarKC7C'] > 0))[0]
specgal['LogMstar'][ind] = specgal['LogMstarKC7C'][ind]

# Override with KC19C where valid
ind = np.nonzero((specgal['LogMstarKC19C'] * 0 == 0) & (specgal['LogMstarKC19C'] > 0))[0]
specgal['LogMstar'][ind] = specgal['LogMstarKC19C'][ind]

# Finally, override with WBJ where valid
ind = np.nonzero((specgal['LogMstarWBJ'] * 0 == 0) & (specgal['LogMstarWBJ'] > 0))[0]
specgal['LogMstar'][ind] = specgal['LogMstarWBJ'][ind]

# --- Now for the galaxies with visually assigned mass type ---

ind = np.nonzero(specgal['FlagMassCheck'] == 0)
specgal['LogMstar'][ind] = specgal['LogMstarWBJ'][ind]
ind = np.nonzero(specgal['FlagMassCheck'] == 1)
specgal['LogMstar'][ind] = specgal['LogMstarFSF'][ind]
ind = np.nonzero(specgal['FlagMassCheck'] == 2)
specgal['LogMstar'][ind] = specgal['LogMstarKC19C'][ind]
ind = np.nonzero(specgal['FlagMassCheck'] == 3)
specgal['LogMstar'][ind] = specgal['LogMstarKC7C'][ind]
ind = np.nonzero(specgal['FlagMassCheck'] == 4)
specgal['LogMstar'][ind] = specgal['LogMstarMan'][ind]

print("Number of EXCLUDED galaxies:", np.count_nonzero(specgal['Redshift'] < -1))
print("Number of MANUAL MASS galaxies:", np.count_nonzero(specgal['LogMstarMan'] >= 0))
print(f"Number of galaxies with FMC=4:", np.count_nonzero(specgal['FlagMassCheck'] == 4))

print("Objects flagged as manual and with invalid manual mass:",
	np.nonzero((specgal['FlagMassCheck'] == 4) & (specgal['LogMstarMan'] <= 0)))

ind_spur_man = np.nonzero((specgal['FlagMassCheck'] != 4) & (specgal['LogMstarMan'] > 0))[0]
print("Objects not flagged as manual but with manual mass:", ind_spur_man)

if len(ind_spur_man) == 1 and ind_spur_man[0] == 206958:
	print(f"   ... all fine, 206958 was overridden as flag==3.")

print("Number of galaxies with invalid mass:", np.count_nonzero(specgal['LogMstar'] * 0 != 0))

# Extract the final selection catalogue
ind_sel = np.nonzero((specgal['Redshift'] > -1) & (specgal['Redshift'] < 0.11) & (specgal['LogMstar'] > 8.0))[0]
print(len(ind_sel))
specsel = specgal[ind_sel]
specsel['IndexSpecGalBasic'] = ind_sel

specsel.write(f'{data_dir}/{output_file}', format='fits', overwrite=True)
