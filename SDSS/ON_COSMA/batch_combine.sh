#!/bin/bash

percs=(
    100
    95
    90
    85
    80
    75
    70
    65
    60

)

for i in "${percs[@]}"; do
    echo "$i"
    python3 combine_flamingo_obs_data.py --perc $i --nfiles 15
done




