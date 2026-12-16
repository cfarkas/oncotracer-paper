# Group similar DNA methylation profiles. No diagnostic or lineage label enters the graph.
suppressPackageStartupMessages(library(igraph))
files <- commandArgs(trailingOnly = TRUE)
g <- simplify(graph_from_edgelist(as.matrix(read.table(files[1])), directed = FALSE))
groups <- cluster_walktrap(g, steps = 4)
k <- round(vcount(g) / 20)
id <- cut_at(groups, no = k)
write.table(id, files[2], col.names = FALSE, row.names = FALSE)
