#!/bin/bash -l
#
#SBATCH --ntasks 36
#SBATCH --tasks-per-node 18
#SBATCH --mem=0
#SBATCH -J 7-ObsData_G3-76_fcXXX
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
module load python

#python3 extract_flamingo_data_simplified_c7.py \
#python3 extract_flamingo_data_simplified_c7.py \
mpirun -np 36 python3 extract_flamingo_data_simplified_c7.py \
       --datafile FlamingoExtract_L1m8_msc0p1_S76_20kpcC_ML9p4.hdf5 \
       --lcode L1m8 \
       --mstarcoda 20kpcC \
       --aperture inclusive \
       --fraction XXX \
       --mstarlim 9.7 \
       --mseedlim 10.6 \
       --zred 0.1
