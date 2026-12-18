#!/bin/bash -l
#
#SBATCH --ntasks 28
#SBATCH --mem 0
#SBATCH -J SDSS-S1LS
#SBATCH -o out.%J.out
#SBATCH -e err.%J.err
#SBATCH -p cosma7
#SBATCH -A dp004  #e.g. dp004
#SBATCH -t 10:00:00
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

mpirun -np 28 python3 analyse_seed_features_multifc.py \
       --libfile FlamingoObsDataMultitier_L1m9Sz_msc0p1_S76_50kpc_inclusive_ML10p2-Msmin10p9_J26.hdf5 \
       --seeddir SDSS \
       --seedfile S1-10p2 \
       --outfile S1L1S-10p2-SeedValues.hdf5 \
       --pcstartfeature logm \
       --finalfeature \
       --nfinal 100 \
       --nfinalmin 100 \
       --nfinalp 100 \
       --nfinalminp 100 \
       --nopcen

