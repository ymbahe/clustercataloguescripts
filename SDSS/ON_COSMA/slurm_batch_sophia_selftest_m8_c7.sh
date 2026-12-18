#!/bin/bash -l
#
#SBATCH --ntasks 28
#SBATCH -J ST-G2-100p-PCEN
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
mpirun -np 28 python analyse_test_features_multifc.py \
       --seedfile EvalSeedFeatures_L1m8_100p-msc0p1_S76_20kpcC_ic_N1e5B_ML9p4-Msmin10p6_J26.dat \
       --libfile FlamingoObsDataMultitier_L1m8_msc0p1_S76_20kpcC_inclusive_ML9p4-Msmin10p5_J26.hdf5 \
       --outfile SeedResults_L1m8_ML9p4-Msmin10p6_100p_N1e5B_J26.hdf5 \
       --pcstartfeature logm \
       --finalfeature \
       --nfinal 100 \
       --nfinalmin 100 \
       --nfinalp 100 \
       --nfinalminp 100
