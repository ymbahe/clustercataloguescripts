#!/bin/bash -l
#
#SBATCH --ntasks 84
#SBATCH --mem 0
#SBATCH -J SDSS-S2
#SBATCH -o out.%J.out
#SBATCH -e err.%J.err
#SBATCH -p cosma7
#SBATCH -A dp004  #e.g. dp004
#SBATCH -t 72:00:00
#SBATCH --mail-type=ALL
#SBATCH --mail-user=yannick.bahe@nottingham.ac.uk

module purge
module purge #  Doppelt haelt besser...

#load the modules used to build your program.
module load intel_comp
module load compiler-rt tbb compiler mpi
module load hdf5
module load openmpi/5.0.3
module load python/3.12.4

mpirun -np 84 python3 analyse_seed_features_multifc.py \
       --libfile FlamingoObsDataMultitier_L2p8m9z_msc0p1_S77_50kpc_inclusive_ML10p55-Msmin11p1_J26.hdf5 \
       --seeddir SDSS \
       --seedfile S2-10p55 \
       --outfile S2-10p55-SeedValues.hdf5 \
       --pcstartfeature logm \
       --finalfeature \
       --nfinal 100 \
       --nfinalmin 100 \
       --nfinalp 100 \
       --nfinalminp 100

