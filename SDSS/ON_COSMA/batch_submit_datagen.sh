#!/bin/bash

#    0.90
#    0.85
#    0.80
#    0.75

#    0.65
#    0.60
#    0.70

percs=(
    1.00
    0.95
    0.90
    0.85
    0.80
    0.75
    0.70
    0.65
    0.60
)
for i in "${percs[@]}"; do
    echo "$i"
    cp slurm_batch_datagen_c7_L1m9.sh slurm_batch_datagen_c7_temp.sh
    sed -i -e "s/XXX/$i/g" slurm_batch_datagen_c7_temp.sh
    sbatch < slurm_batch_datagen_c7_temp.sh
done


