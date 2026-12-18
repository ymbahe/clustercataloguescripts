"""Measure masses of xseeds and build their data table."""

import numpy as np
from astropy.table import Table
import h5py as h5
import sophia.haloes
import sophia.plot
import matplotlib.pyplot as plt

data_dir = '/Users/ybahe/Projects/ColibreSatelliteQuenching/DATA/SDSS'
xseed_cand_file = f'{data_dir}/XSeedSelection_0.dat'
#xseed_longlist_file = f'{data_dir}/XSeedLonglist.dat'
xseed_longlist_file = f'{data_dir}/XseedCandidates_0.dat'
#galaxy_file = f'{data_dir}/WiscLowzGalaxies_Dec25.tab'
galaxy_file = f'{data_dir}/WiscLowzGalaxies_Jan26_z0p00-0p025-M10p0.dat'

flamingo_library_file = (
	'/Users/ybahe/Projects/ColibreSatelliteQuenching/DATA/FlamingoObsData/'
	'FlamingoObsData_L2p8m9_90p-msc0p1_S78_50kpc_unified_inclusive_ML10p0.hdf5' #_Msmin11p1.hdf5'
)

output_file = (
	f'{data_dir}/'
	'SeedValuesNoM_WBJ_L2p8m9-90p-msc0p1_50kpc_VSL-NMIN100-PCLOGM_XSeeds-0.hdf5'
)
output_tab_file = f'{data_dir}/XSeedsNoM-0.dat'

m_edges = np.arange(12.0, 16.01, 0.25)
n_weight_bins = len(m_edges) - 1

logm_min = 13.5

# Switch to bypass lengthy recomputation of seedvalues (True by default)
recompute_seedvalues = True

# =======================================================================

def load(file):
    data = {}
    with h5.File(file, 'r') as f:
        for key in f:
            data[key] = f[key][...]
    return data


xc = Table.read(xseed_cand_file, format='ascii')
xcc = Table.read(xseed_longlist_file, format='ascii')

# Load galaxy catalogue
print(f"Loading galaxy catalogue from '{galaxy_file}'...")
wjgal = Table.read(galaxy_file, format='ascii')
wjgal['Logmstar'] = wjgal['LogMstar']

# Load simulation library
print(f"Loading simulation library from '{flamingo_library_file}'...")
fdata = load(flamingo_library_file)
lib_logmass = np.log10(fdata['M200'])
lib_cenflag = fdata['CenFlag']
lib_features = sophia.haloes.features_from_data(fdata)

# Loop through individual unseeds to build and analyse features
nx = len(xc)
print(f"Processing {nx} xseed candidates...")

if recompute_seedvalues:

	# Set up output arrays
	seedvalues_x = {}
	seedvalues_x['IndividualMasses'] = np.zeros((nx, 100))
	seedvalues_x['LogMass16'] = np.zeros(nx)
	seedvalues_x['LogMass50'] = np.zeros(nx)
	seedvalues_x['LogMass84'] = np.zeros(nx)
	seedvalues_x['Weights'] = np.zeros((nx, n_weight_bins))

	for iix in range(nx):
	    target = {
	        'RA': xc['RA'][iix],
	        'DEC': xc['DEC'][iix],
	        'Redshift': xc['Redshift'][iix],
	        'Logmstar': np.nan
	    }

	    print(f"#{iix}...")

	    #if xc['Index'][iix] != 248: continue
	    #if iix != 0: continue
	    
	    # Keep option to deal with survey edge in for now, but hard-code
	    # boundary distance to a large value so this is not triggered.
	    bdist = 10.0
	    sdata = sophia.haloes.get_feature_data(dict(wjgal), target=target)
	    mf_seed = sophia.haloes.features_from_data(sdata, ftype='mass')

	    if bdist < 2.0:
	        mf_seed['logmapxwide'] = np.nan
	        mf_seed['ngalxwide'] = np.nan
	        mf_seed['massgapxwide'] = np.nan
	    
	    if bdist < 1.0:
	        mf_seed['velmeanxwide'] = np.nan
	        mf_seed['veldispxwide'] = np.nan 
	        mf_seed['logmapwide'] = np.nan
	        mf_seed['ngalwide'] = np.nan
	        mf_seed['massgapwide'] = np.nan
	        
	    if bdist < 0.5:
	        mf_seed['velmeanwide'] = np.nan
	        mf_seed['veldispwide'] = np.nan
	        mf_seed['logmap'] = np.nan
	        mf_seed['ngal'] = np.nan
	        mf_seed['massgap'] = np.nan
	    
	    if bdist < 0.25:
	        mf_seed['velmean'] = np.nan
	        mf_seed['veldisp'] = np.nan
	        mf_seed['logmapcen'] = np.nan
	        mf_seed['ngalcen'] = np.nan
	        mf_seed['massgapcen'] = np.nan
	    
	    if bdist < 0.1:
	        mf_seed['velmeancen'] = np.nan
	        mf_seed['veldispcen'] = np.nan

	    mf_seed['massgap'] = np.nan
	    mf_seed['massgapcen'] = np.nan
	    mf_seed['massgapwide'] = np.nan
	    mf_seed['massgapxwide'] = np.nan

	    mm, samples, used_features = sophia.match.find_matched_sample(
	        dict(mf_seed),
	        lib_features, lib_logmass,
	        verbose=False,
	        mode='regression',
	        feature_selector='correlation',
	        centrals_only=True,
	        lib_cenflag=lib_cenflag,
	        n_preselect=3,
	        sample_selection='slope',
	        factor=2.0,
	        n_final=100,
	        return_weights=False,
	        coeff_type='spearman',
	        start_feature=None, #'logm',
	        min_delta_mstar_start=0.5,
	        min_n_final=100,
	        return_step_samples=True,
	        find_best_step=False
	    )

	    seedvalues_x['IndividualMasses'][iix, :] = mm
	    logm = np.percentile(mm, [15.9, 50.0, 84.1])
	    seedvalues_x['LogMass16'][iix] = logm[0]
	    seedvalues_x['LogMass50'][iix] = logm[1]
	    seedvalues_x['LogMass84'][iix] = logm[2]
	    m_edges = np.arange(12.0, 16.01, 0.25)
	    mnum, edges = np.histogram(mm, bins=m_edges)
	    mweights = mnum / len(mm)
	    seedvalues_x['Weights'][iix, :] = mweights
	    
	    sophia.plot.plot_mass_finding(mm, samples, used_features, maxf=None)
	    plt.savefig(f'XS1X/X{xc['Index'][iix]}.pdf')
	    plt.close()

	    print(f"   {logm[1]:.2f}")

	print(f"Writing output to '{output_file}'...")
	with h5.File(output_file, 'w') as o:
		for key in seedvalues_x:
			o[key] = seedvalues_x[key]

else:
	seedvalues_x = load(output_file)

# Finally, record key data directly as a table

ind_xseed = np.nonzero(seedvalues_x['LogMass50'] > logm_min)[0]
print(f"There are {len(ind_xseed)} XSeeds above the mass threshold.")

xseeds = Table()
xseeds['RA'] = xc['RA'][ind_xseed]
xseeds['DEC'] = xc['DEC'][ind_xseed]
xseeds['Redshift'] = xc['Redshift'][ind_xseed]
xseeds['Name'] = xc['Name'][ind_xseed]
xseeds['CandidateIndex'] = xc['Index'][ind_xseed]
xseeds['CenFlag'] = xc['CenFlag'][ind_xseed]
xseeds['ShortlistIndex'] = ind_xseed

ind_real = np.nonzero(xc['Index'][ind_xseed] < 1000)[0]
source_real = xcc['Source'][xc['Index'][ind_xseed[ind_real]]]
source_ind_real = xcc['SourceIndex'][xc['Index'][ind_xseed[ind_real]]]
xseeds['Source'] = np.zeros(len(ind_xseed), dtype=source_real.dtype)
xseeds['Source'][ind_real] = source_real
xseeds['SourceIndex'] = np.zeros(len(ind_xseed), dtype=source_ind_real.dtype)
xseeds['SourceIndex'][ind_real] = source_ind_real

for key in ['LogMass16', 'LogMass50', 'LogMass84']:
	xseeds[key] = seedvalues_x[key][ind_xseed]

xseeds.write(output_tab_file, format='ascii', overwrite=True)


