#!/bin/bash

ds_names=(cora_cc citeseer_cc cora_ca dblp_ca)
atk_rates=("0.05")
thrd_homos=("-1" "0.05" "0.1" "0.2" "0.3")

for ds_name in "${ds_names[@]}";
do
    for atk_rate in "${atk_rates[@]}";
    do
        for thrd_homo in "${thrd_homos[@]}";
        do
            python3 -u main.py --gpu 0 --dataset ${ds_name} --atk_rate ${atk_rate} --thrd_homo ${thrd_homo}
            wait
        done
    done
done
