# -*- coding: utf-8 -*-
"""
Created on Tue Apr  9 16:17:40 2024

@author: Mustafa Topsakal
"""

import classification, data_handling
import numpy as np
import os, re, sys, time

fe_start_index = data_handling.fe_start_index

#Definition input-output folder and result file
#Paths are built from the repository root, so the script can be run from any directory
repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
normal_scenario_path = os.path.join(repo_root, "tsn_dataset", "raw_dataset", "normal_scenario")
attack_scenarios_path = os.path.join(repo_root, "tsn_dataset", "raw_dataset", "attack_scenarios")
ml_ds_path = os.path.join(repo_root, "tsn_dataset", "ml_dataset")
#Each run writes to its own file; the published output/results.txt is left untouched
results_path = os.path.join(repo_root, "output", time.strftime("results_%Y%m%d_%H%M%S.txt"))

def list_csv_files(folder):
    #Only CSV files, in natural order (as1, as2, ..., as10, ...)
    files = [f for f in os.listdir(folder) if f.lower().endswith(".csv")]
    return sorted(files, key=lambda f: [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", f)])

start_time = time.perf_counter()

#Take full path non_attack scenario
ns_files = list_csv_files(normal_scenario_path)
if not ns_files:
    sys.exit(f"No CSV file found in {normal_scenario_path}")
ns_file = ns_files[0]
ns_full_path = os.path.join(normal_scenario_path, ns_file)

#Read non_attack scenario, apply data proccessing and feature extraction
print("Non-attack scenario is being created...")
dataNormal, labelsNormal, normal_count_zeros, normal_count_ones = data_handling.data_processing(ns_full_path)        
dataNormal = data_handling.feature_extraction(dataNormal)
labelsNormal = labelsNormal[fe_start_index:]
print(f"Number of Zeros:{normal_count_zeros} - Number Of Ones:{normal_count_ones} - Total Number:{normal_count_zeros + normal_count_ones}")

#After applying feature extraction add the data to the ML_dataset folder  
data_handling.write_output(dataNormal, labelsNormal, os.path.join(ml_ds_path, ns_file))

#Write information about normal scenario to file
with open(results_path, "a+", encoding='utf-8') as result_file:
    result_file.write(ns_file + "\n")
    result_file.write(f"Number of Zeros:{normal_count_zeros} - Number Of Ones:{normal_count_ones} - Total Number:{normal_count_zeros + normal_count_ones}\n")
    result_file.write("---------------------------------------\n")

#Run all scenarios with all ML algorithms
for attack_sce in list_csv_files(attack_scenarios_path):

    print(f"\nAttack dataset is being created for: {attack_sce}")
    attack_sce_path = os.path.join(attack_scenarios_path, attack_sce)

    dataAttack, labelsAttack, attack_count_zeros, attack_count_ones = data_handling.data_processing(attack_sce_path)
    dataAttack = data_handling.feature_extraction(dataAttack)
    labelsAttack = labelsAttack[fe_start_index:]
    
    print(f"Number of Zeros:{attack_count_zeros} - Number Of Ones:{attack_count_ones} - Total Number:{attack_count_zeros + attack_count_ones}")

    #After applying feature extraction add the data to the ML_dataset folder  
    data_handling.write_output(dataAttack, labelsAttack, os.path.join(ml_ds_path, attack_sce))

    #Write information about attack scenario to file
    with open(results_path, "a+", encoding='utf-8') as result_file:
        result_file.write("\n" + attack_sce + "\n")
        result_file.write(f"Number of Zeros:{attack_count_zeros} - Number Of Ones:{attack_count_ones} - Total Number:{attack_count_zeros + attack_count_ones}")
        result_file.write("\n---------------------------------------\n")

    #Include normal scenario
    #all_data = dataNormal + dataAttack
    #all_labels = labelsNormal + labelsAttack
    
    #Considering the data imbalance: If only attack scenario will be used
    all_data = dataAttack
    all_labels = labelsAttack
    
    all_data = np.array(all_data)
    all_labels = np.array(all_labels)
        
    for classifier_index in range(len(classification.ml_methods)):
        model_name = classification.ml_methods[classifier_index][0]
        print(f"\nTraining and testing process is starting with {model_name} in {attack_sce}")
        with open(results_path, "a+", encoding='utf-8') as output_file:
            output_file.write(attack_sce + "\n")
            output_file.write(classification.classify(all_data, all_labels, classifier_index))
            output_file.write("---------------------------------------\n")
            print(f"Results have been written to the file {results_path}")
     
end_time = time.perf_counter()
elapsed_time = end_time - start_time
hours, rem = divmod(elapsed_time, 3600)
minutes, seconds = divmod(rem, 60)

print(f"Total time: {int(hours)} hour, {int(minutes)} minute, {seconds:.2f} second")