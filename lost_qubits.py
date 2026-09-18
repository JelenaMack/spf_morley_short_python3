import os
import pandas as pd
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path
import json
import csv
import ast


fs = 15
base_dir = Path(__file__).resolve().parent
dr = base_dir/"time_data"

date_list = ["2026-09-11_backup"]
time_list = ["172836"]

graph_list = []
df_list = []
mol_list = []


out_list = []
for a in date_list:
    dir_name = os.path.join(dr, a)
    for file in os.listdir(dir_name):
        if file.endswith(".csv"):
            for t in time_list:
                if t not in file:
                    continue
                if "_meta" in file or "_map" in file:
                    continue

                if "_min" in file or "_build" in file:
                    continue
                if "n2" not in file:
                    continue


                with open(os.path.join(dir_name, file), "r") as f:
                    data = list(csv.reader(f))
                    # data = [[ast.literal_eval(x) for x in row] for row in csv.reader(f)]

data = [[ast.literal_eval(x)  for ele in row for x in ele] for i, row in enumerate(data) if i !=0]
lost_qubit_list = [ele[1:] for ele in data]

print(len(lost_qubit_list))
