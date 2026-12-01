import pandas as pd


def txt_to_csv(txt_file, csv_file=None, separator=' '):
    """
    Convert a TXT file to CSV format.

    Parameters
    ----------
    txt_file
        Path to the input TXT file.
    csv_file
        Optional output path. By default, use the input path with a CSV extension.
    """
    # When no output filename is supplied, replace the extension of the input file.
    if csv_file is None:
        csv_file = txt_file.replace('.txt', '.csv')

    # Read the TXT file with the specified separator, which defaults to a space, and no header row.
    df = pd.read_csv(txt_file, sep=separator, header=None, names=['i', 'j','t'])
    #df = df.drop('1', axis=1)
    # Save the data to a CSV file.
    start_t = df['t'][0]
    df['t'] = df['t'] - start_t
    df['i'] = df['i'] - 1
    df['j'] = df['j'] - 1
    df.to_csv(csv_file, index=False)

    print(f"Converted {txt_file} -> {csv_file}")
    return csv_file


# Usage example
if __name__ == "__main__":
    input_ = '../datasets/ia-enron-employees.txt'
    # output = '../random_graphs/sx-mathoverflow.csv'
    txt_to_csv(input_, separator=',')