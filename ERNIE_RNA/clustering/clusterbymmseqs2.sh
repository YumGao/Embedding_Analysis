#!/bin/bash

# Create output and temporary directories
mkdir -p mmseqs_out
mkdir -p tmp

# Run MMseqs2 easy-linclust and measure time
echo "Starting MMseqs2 easy-linclust clustering..."
start_time=$(date +%s)

time mmseqs easy-linclust highquaset_2M.fasta mmseqs_out/highquaset_2M.clu tmp --min-seq-id 0.1 --cov-mode 0 -c 0.5 --kmer-per-seq 129 --similarity-type 2

end_time=$(date +%s)
duration=$((end_time - start_time))

echo "Clustering completed in $duration seconds."
