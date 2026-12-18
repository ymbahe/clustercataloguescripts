#!/bin/bash -l
#
#SBATCH --ntasks 1
#SBATCH --mem 0
#SBATCH -J SDSS-S0R
#SBATCH -o out.%J.out
#SBATCH -e err.%J.err
#SBATCH -p cosma7
#SBATCH -A dp004  #e.g. dp004
#SBATCH -t 03:30:00
#SBATCH --mail-type=ALL
#SBATCH --mail-user=yannick.bahe@nottingham.ac.uk

module purge
module purge
#load the modules used to build your program.
module load intel_comp
module load compiler-rt tbb compiler mpi
module load hdf5
module load openmpi/5.0.3
module load python/3.12.4

#python3 analyse_seed_features.py \
#       
#
#

#       --libfile ColibreObsData_L400m7_100p-msc0p1_S127_50kpcC_unified_inclusive.hdf5 \
#       --outfile SeedValues_GXH_L1m8-100p-msc0p1_20kpcC_VSL-NM100-PCLOGM-FIXMSTAR.hdf5 \
#
#       --libfile FlamingoObsData_L2p8m9_90p-msc0p1_S78_50kpc_unified_inclusive_ML10p0_Msmin11p1.hdf5 \

# _Msmin10p4.hdf5 \

#mpirun -np 60 python3 analyse_seed_features.py \
#python3 analyse_seed_features.py \
#
    #mpirun -np 64 python3 analyse_seed_features.py \
#        --libfile FlamingoObsData_L2p8m9_90p-msc0p1_S77_50kpc_inclusive_ML10p1-Msmin10p9.hdf5 \
#        --nopcen
#mpirun -np 28 python3 analyse_seed_features_multifc.py \
python3 reanalyse_seed_features_multifc.py \
       --libfile FlamingoObsDataMultitier_L2p8m9z_msc0p1_S77_50kpc_inclusive_ML10p2-Msmin10p9_J26.hdf5 \
       --seeddir SDSS \
       --seedfile S1-10p2 \
       --outfile SeedValues_S1-10p2-O26-RE2398.hdf5 \
       --pcstartfeature logm \
       --finalfeature \
       --nfinal 100 \
       --nfinalmin 100 \
       --nfinalp 100 \
       --nfinalminp 100 \
       --selfile S1-10p2-ReEvaluate2398.dat

