#!/bin/bash

ds_names=(cora_cc citeseer_cc cora_ca dblp_ca)
atk_rates=("0" "0.05")

for ds_name in "${ds_names[@]}";
do
    for atk_rate in "${atk_rates[@]}";
    do
        if [ "${atk_rate}" = "0" ]; then
            echo "Clean"
            python3 -u main.py --gpu 0 --dataset ${ds_name} --atk_rate ${atk_rate} --thrd_homo -1
        else
            echo "Adv. Attack"
            python3 -u main.py --gpu 0 --dataset ${ds_name} --atk_rate ${atk_rate}
        fi
        wait
    done
done
