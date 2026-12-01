import numpy as np
import random
import pandas as pd
from scipy.sparse import csr_matrix
from copy import copy


def RandomizeGraphWithRatio(args, shuffle_ratio=1.0):
    """
    Shuffle a configurable fraction of edges using the RandomizeGraph strategies.

    Parameters
        args: (DFt, DFttau, type_of_shuffling, tres)
        shuffle_ratio (float) is the fraction of edges to shuffle, from 0 to 1.
            A ratio of 0.3 randomizes 30% of the edges and retains the other 70%.

    Returns
        new_df (DataFrame) contains the shuffled edge list with columns (i, j, t, τ).
    """
    DFt, type_of_shuffling, tres = args
    dft = copy(DFt)

    # Separate the edges selected for shuffling.
    n_edges = len(dft)
    n_shuffle = int(n_edges * shuffle_ratio)
    if n_shuffle == 0:
        # Return the original graph when the shuffle ratio is zero.
        result = dft.copy()
        result['τ'] = 1
        return result

    shuffle_part = dft.sample(n=n_shuffle, random_state=None)
    remain_part = dft.drop(shuffle_part.index)

    # Get the node information and time range.
    all_nodes = np.unique(dft[['i', 'j']].values)
    n = len(all_nodes)
    shuffle_part = shuffle_part.copy()
    shuffle_part.t = (shuffle_part.t / tres).astype(int)
    T = max(shuffle_part.t.max() + 1, 1)

    # Shuffle shuffle_part using the selected strategy.
    if type_of_shuffling == 'random':
        idx1 = np.random.choice(np.arange(n), len(shuffle_part))
        idx2 = np.random.choice(np.arange(n), len(shuffle_part))
        idxt = np.random.choice(np.arange(T), len(shuffle_part))
        new_shuffled = pd.DataFrame({
            'i': np.minimum(idx1, idx2),
            'j': np.maximum(idx1, idx2),
            't': idxt
        })

    elif type_of_shuffling == 'sequence':
        all_times = shuffle_part.t.unique()
        shuffled_times = copy(all_times)
        random.shuffle(shuffled_times)
        NewTimeMap = dict(zip(all_times, shuffled_times))
        new_shuffled = pd.DataFrame()
        new_shuffled['i'] = shuffle_part.i
        new_shuffled['j'] = shuffle_part.j
        new_shuffled['t'] = shuffle_part.t.map(lambda x: NewTimeMap[x])

    elif type_of_shuffling == 'time':
        new_shuffled = pd.DataFrame()
        new_shuffled['i'] = np.minimum(shuffle_part.i, shuffle_part.j)
        new_shuffled['j'] = np.maximum(shuffle_part.i, shuffle_part.j)
        new_shuffled['t'] = np.random.choice(np.arange(T), len(shuffle_part))

    elif type_of_shuffling == 'active_snapshot':
        df_idx = shuffle_part.set_index('t')
        times = df_idx.index.unique()
        Ev = [len(df_idx.loc[t]) for t in times]
        ActiveV = [np.unique(df_idx.loc[t][['i', 'j']].to_numpy()) for t in times]
        idx1 = np.concatenate([np.random.choice(Active, E) for Active, E in zip(ActiveV, Ev)])
        idx2 = np.concatenate([np.random.choice(Active, E) for Active, E in zip(ActiveV, Ev)])
        idxt = np.concatenate([[t] * E for t, E in zip(times, Ev)])
        new_shuffled = pd.DataFrame()
        new_shuffled['i'] = np.minimum(idx1, idx2)
        new_shuffled['j'] = np.maximum(idx1, idx2)
        new_shuffled['t'] = idxt

    elif type_of_shuffling == 'activity_driven':
        df = shuffle_part
        mapped = []
        for i in range(n):
            for j in range(i + 1, n):
                mapped.append([i, j])
        mapped = np.array(mapped)
        mapping = dict(zip(np.arange(len(mapped[:, 0])), mapped))
        E = len(df)
        A = csr_matrix((np.ones(len(df)), (df.i, df.j)), shape=(n, n))
        A = A + A.T
        a = A @ np.ones(n)
        ActivityDict = dict(zip(np.arange(n), a))
        P = np.array([ActivityDict[x[0]] * ActivityDict[x[1]] for x in mapped])
        P /= np.sum(P)
        new_edges = np.random.choice(np.arange(len(mapped[:, 0])), E, p=P)
        new_edges = np.array([mapping[x] for x in new_edges])
        new_shuffled = pd.DataFrame(columns=['i', 'j', 't'])
        new_shuffled.i = new_edges[:, 0]
        new_shuffled.j = new_edges[:, 1]
        new_shuffled.t = np.random.choice(np.arange(T), len(new_shuffled))
        all_new_nodes = np.unique(new_edges)
        excluded = np.arange(n)[np.logical_not(np.isin(np.arange(n), all_new_nodes))]
        for exc in excluded:
            j = np.random.randint(n)
            while j == exc:
                j = np.random.randint(n)
            new_row = {'i': np.min([j, exc]), 'j': np.max([j, exc]), 't': np.random.randint(T)}
            new_row_df = pd.DataFrame([new_row])
            new_shuffled = pd.concat([new_shuffled, new_row_df], ignore_index=True)

    else:
        raise DeprecationWarning('Invalid type_of_shuffling')

    # Add τ to both parts.
    remain_part = remain_part.copy()

    # Merge the shuffled and unshuffled parts.
    new_df = pd.concat([remain_part[['i', 'j', 't']], new_shuffled[['i', 'j', 't']]], ignore_index=True)
    new_df = new_df.sort_values(by='t').reset_index(drop=True)
    # new_df = new_df.groupby(['i', 'j', 't']).sum().reset_index()

    return new_df


def generateSequence2(outputfolder, model, args, ratio, n_graphs, verbose=True, append_name='.csv'):
    '''This function generates a sequence of graphs that have a common generative model in each block

    Use: generateSequence(outputfolder, model, args, n_graphs)

    Inputs:
        * outputfolder : directory to which the files will be saved
        * model (function): function of the generative model to be considered
        * args (list of lists): arguments of model
        * n_graphs (int): number of graphs to be generated

    Optional inputs:
        * verbose (boolean): if True (default) prints the progress bar
        * append_name (string): what goes at the end of the file name. Can be used to change the extension or also part of the name of the file. By default `.csv`

    Outputs:
        * this function will output the edgelist representation of the generated graphs numbered in ascending order.
    '''

    for i in range(n_graphs):

        df = model(args, ratio)
        df.to_csv(outputfolder + '/EL' + str(i + 1) + '_' + str(ratio) + append_name, index=False)

        # print progress bar
        if verbose == 1:
            print("[%-25s] %d%%" % ('=' * (int(i / (n_graphs) * 25)) + '>', (i + 1) / (n_graphs) * 100), end='\r')

    return