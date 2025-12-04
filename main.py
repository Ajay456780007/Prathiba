# from Sub_Functions.Read_data import Read_data
from Sub_Functions.Analysis import Analysis


DB = ["KDD99", "UNSW_NB15"]

for i in range(len(DB)):

    # Read_data(DB[i])

    TP = Analysis(DB[i])

    TP.COMP_Analysis()

