#!/bin/bash -l
#
#SBATCH --ntasks 28
#SBATCH --mem 0
#SBATCH -J GAMA-G0
#SBATCH -o out.%J.out
#SBATCH -e err.%J.err
#SBATCH -p cosma7
#SBATCH -A dp004  #e.g. dp004
#SBATCH -t 01:00:00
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


#mpirun -np 28 python3 analyse_seed_features_multifc.py \
python3 analyse_seed_features_multifc.py \
       --libfile FlamingoObsDataMultitier_L1m8_msc0p1_S78_20kpcC_inclusive_ML9p0-Msmin10p4_J26.hdf5 \
       --seeddir GAMA \
       --seedfile G0-9p0 \
       --outfile G0-9p0-SeedValues.hdf5 \
       --pcstartfeature logm \
       --finalfeature \
       --nfinal 100 \
       --nfinalmin 100 \
       --nfinalp 100 \
       --nfinalminp 100

