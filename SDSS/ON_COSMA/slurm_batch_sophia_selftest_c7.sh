#!/bin/bash -l
#
#SBATCH --ntasks 84
#SBATCH -J ST-L2p8m9_S1noScMDS0-95p
#SBATCH -o out.%J.out
#SBATCH -e err.%J.err
#SBATCH -p cosma7
#SBATCH -A dp004  #e.g. dp004
#SBATCH -t 72:00:00
#SBATCH --mail-type=ALL
#SBATCH --mail-user=yannick.bahe@nottingham.ac.uk

module purge
#load the modules used to build your program.
module load intel_comp
module load compiler-rt tbb compiler mpi
module load hdf5
module load openmpi/5.0.3
module load python/3.12.4


# EvalSeedFeatures_L2p8m9_90p-msc0p1_S78_50kpc_ic_N1e4.dat \

# --libfile FlamingoObsData_L2p8m9_90p-msc0p1_S78_50kpc_unified_inclusive_ML10p4_Msmin11p1.hdf5 \

#python analyse_test_features_multifc.py \
mpirun -np 84 python analyse_test_features_multifc.py \
       --seedfile EvalSeedFeatures_L2p8m9_95p-msc0p0_S77_50kpc_ic_N1e5B-CenOnly13p0_ML10p2-Msmin11p0_J26.dat \
       --libfile FlamingoObsDataMultitier_L2p8m9z_msc0p0_S77_50kpc_inclusive_ML10p2-Msmin10p9_J26.hdf5 \
       --outfile SeedResults_L2p8m9zNoSc-MDS0_ML10p2-Msmin11p0-C13p0_95p_N1e5B_J26.hdf5 \
       --pcstartfeature logm \
       --finalfeature \
       --nfinal 100 \
       --nfinalmin 100 \
       --nfinalp 100 \
       --nfinalminp 100 \
       --nopcen \
       --mindmstarstart 0.0 \
       --mindmstarall 0.0
