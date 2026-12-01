import pathlib
from copy import copy
from os import listdir

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from randomize import generateSequence2, RandomizeGraphWithRatio


def SaveShuffledDataWithRatio(Name, ShufflingTypes, tres, n_graphs, ratio, output_folder='../datasets/'):
    # load the two datafiles
    DFt = pd.read_csv('../datasets/' + Name + '.csv')

    dft = copy(DFt)

    # create the shufflings
    for Shuffling in ShufflingTypes:
        print('\n', end='\r')

        args = (dft, Shuffling, tres)

        outputfolder = output_folder + Name.split('-')[0] + '-' + Shuffling

        # creates the folder if it does not exist
        pathlib.Path(outputfolder).mkdir(exist_ok=True)

        # Generate the graphs
        # generateSequence(outputfolder, RandomizeGraph, args, n_graphs, verbose=False)
        generateSequence2(outputfolder, RandomizeGraphWithRatio, args, ratio, n_graphs, verbose=False)

    return


def exp_discrimination_shuffle():
    minutes = 10  # set the resolution
    tres = 3 * minutes  # 3 time-steps correspond to 1 minute
    n_graphs = 100  # number of shufflings to be created

    #FileNames = np.unique([x.split('-')[0] for x in listdir('Graphs')])
    FileNames = ['ia-enron-employees']
    ShufflingTypes = ['active_snapshot', 'activity_driven', 'random', 'sequence', 'time']

    Pl = Parallel(n_jobs=1, verbose=0)

    _ = Pl(delayed(SaveShuffledDataWithRatio)(Name, ShufflingTypes, tres, n_graphs, 0.4) for Name in FileNames)


if __name__ == '__main__':
    exp_discrimination_shuffle()
