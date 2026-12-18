#!/bin/bash -l
#
#SBATCH --ntasks 24
#SBATCH --tasks-per-node 12
#SBATCH --mem=0
#SBATCH -J 7-ObsData_S3-76_fcXXX
#SBATCH -o out.%J.out
#SBATCH -e err.%J.err
#SBATCH -p cosma7
#SBATCH -A dp004  #e.g. dp004
#SBATCH -t 10:00:00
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

#       --usetruemstar

mpirun -np 24 python3 extract_flamingo_data_simplified_c7.py \
       --datafile FlamingoExtract_L2p8m9_msc0p1_S76_50kpc_ML10p9.hdf5 \
       --lcode L2p8m9 \
       --mstarcoda 50kpc \
       --aperture inclusive \
       --fraction XXX \
       --mstarlim 10.9 \
       --mseedlim 11.1 \
       --zred 0.10 \
       --projaxis z
