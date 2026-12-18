"""Find superseeds that need to be classified in addition to existing list.

Started 30 Sep 2026
"""

from astropy.table import Table
import numpy as np
import h5py as h5

from pdb import set_trace

data_dir = '/Users/ybahe/Projects/ClusterCatalogues/DATA/SDSS/'

bit = 'S3-10p9'
bitshort = 'S3'

# The file containing the NEW superseed data
ss_file = f'{bit}-SuperSeeds-Initial.dat'

# The file containing the reference superseed data, which was
# used for the orginal visual classification
sso_file = f'June2026/{bit}-SuperSeeds-Initial.dat'

# The file containing the current full visual classification
vc_file = f'Visual_Classification_{bit}-J26-all.dat'

output_file = f'{bit}-SuperSeeds_Reclassification.dat'

ss = Table.read(f'{data_dir}/{ss_file}', format='ascii')
vc = Table.read(f'{data_dir}/{vc_file}', format='ascii')
sso = Table.read(f'{data_dir}/{sso_file}', format='ascii')

# Check for each new SS whether it needs to be re-classified

list_new = []

m_old_all = np.zeros(len(ss))
p_old_all = np.zeros(len(ss))

for ii in range(len(ss)):
    curr_seed_index = ss['SeedIndex'][ii]
    ind_old = np.nonzero(sso['SeedIndex'] == curr_seed_index)[0]
    m_old = sso['LogMass50'][ind_old[0]] if len(ind_old) == 1 else -1
    m_new = ss['LogMass50'][ii]

    m_old_all[ii] = m_old
    p_old_all[ii] = sso['PCentral'][ind_old[0]] if len(ind_old) == 1 else -1
    
    print(f"[{curr_seed_index}]: {m_old:.3f} --> {m_new:.3f}")
    
    # Does this seed not have a classification yet? Then re-do
    if vc[curr_seed_index]['CenFlag'] < 0:
        print(f"No classification yet for {ii}!")
        list_new.append(ii)
        continue

    # Otherwise, has its PCen changed significantly? Then also re-do
    ind_old = np.nonzero(sso['SeedIndex'] == curr_seed_index)[0]
    if len(ind_old) > 0:
        p_old = sso['PCentral'][ind_old][0]
        p_new = ss['PCentral'][ii]
        if np.abs(p_old - p_new) > 0.1:
            print(f"[{ii}]: PCentral changed: {p_old:.3f} --> {p_new:.3f}")
            list_new.append(ii)
            continue

print(f"There are {len(list_new)} superseeds that require (re-)inspection.")

tab_new = Table()
tab_new['SeedIndex'] = ss['SeedIndex'][list_new]
tab_new['LogMass'] = ss['LogMass50'][list_new]
tab_new['LogMassOld'] = m_old_all[list_new]
tab_new['PCentral'] = ss['PCentral'][list_new]
tab_new['PCentralOld'] = p_old_all[list_new]
tab_new.write(f'{data_dir}/{output_file}', format='ascii', overwrite=True)


