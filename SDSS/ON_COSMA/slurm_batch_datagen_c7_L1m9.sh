#!/bin/bash -l
#
#SBATCH --ntasks 15
#SBATCH --tasks-per-node 15
#SBATCH --mem=0
#SBATCH -J 7-ObsData_S1L-76_fcXXX
#SBATCH -o out.%J.out
#SBATCH -e err.%J.err
#SBATCH -p cosma7
#SBATCH -A dp004  #e.g. dp004
#SBATCH -t 01:00:00
#SBATCH --mail-type=ALL
#SBATCH --mail-user=yannick.bahe@nottingham.ac.uk

module purge
#load the modules used to build your program.
module load intel_comp
module load compiler-rt tbb compiler mpi
module load hdf5
module load openmpi/5.0.3
module load python

#python3 extract_flamingo_data_simplified_c7.py \
#python3 extract_flamingo_data_simplified_c7.py \
mpirun -np 15 python3 extract_flamingo_data_simplified_c7.py \
       --datafile FlamingoExtract_L1m9-LOW_SIGMA8_msc0p1_S76_50kpc_ML10p2.hdf5 \
       --lcode L1m9L \
       --mstarcoda 50kpc \
       --aperture inclusive \
       --fraction XXX \
       --mstarlim 10.2 \
       --mseedlim 10.9 \
       --zred 0.05 \
       --projaxis z
