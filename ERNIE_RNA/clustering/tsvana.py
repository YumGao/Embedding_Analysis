import pandas as pd
import argparse

def main():
    parser = argparse.ArgumentParser(description="Analyze MMseqs2 easy-linclust clustering results.")
    parser.add_argument("-tsv", "--tsv_file", required=True, help="Path to the MMseqs2 cluster TSV file")
    args = parser.parse_args()

    # Load the TSV file
    df = pd.read_csv(args.tsv_file, sep="\t", header=None, names=["representative", "member"])

    # Compute metrics
    total_sequences = pd.unique(df["member"]).size
    total_clusters = pd.unique(df["representative"]).size

    # Output results
    print(f"Total input sequences: {total_sequences}")
    print(f"Total clusters formed: {total_clusters}")

if __name__ == "__main__":
    main()

