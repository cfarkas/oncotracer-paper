#!/usr/bin/env Rscript
args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args)==2)
refdir <- args[1]; outdir <- args[2]
dir.create(outdir, recursive=TRUE, showWarnings=FALSE)
cts <- c('Astro','Micro','Endo','Oligo','OPC','Inh','Exc')
for (dataset in c('Lee','Tian')) {
  e <- new.env(); load(file.path(refdir,paste0(dataset,'_7ct_WGBS.rda')),envir=e)
  sig <- get(paste0(dataset,'_sig_all_WGBS'),e)
  dm <- get(paste0(dataset,'_DF_WGBS'),e)
  stopifnot(all(cts %in% colnames(sig)),all(c('TargetID',cts) %in% colnames(dm)))
  common <- intersect(rownames(sig),as.character(dm$TargetID))
  b <- as.matrix(sig[common,cts]); p <- as.matrix(dm[match(common,dm$TargetID),cts])
  keep <- rowSums(is.finite(b) & b>=0 & b<=1)==length(cts)
  b <- b[keep,,drop=FALSE]; p <- p[keep,,drop=FALSE]; common <- common[keep]
  selected <- character(); marker_for <- vector('list',length(common))
  counts <- list()
  for (i in seq_along(cts)) {
    effect <- abs(b[,i]-rowMeans(b[,-i,drop=FALSE]))
    ok <- which(is.finite(p[,i]) & p[,i]<0.01 & effect>=0.2)
    ordered <- ok[order(p[ok,i],-effect[ok],common[ok])]
    chosen <- head(ordered,5000)
    selected <- union(selected,common[chosen])
    for (j in chosen) marker_for[[j]]<-c(marker_for[[j]],cts[i])
    counts[[i]]<-data.frame(dataset=dataset,cell_type=cts[i],eligible=length(ok),selected=length(chosen))
  }
  ix <- match(selected,common)
  output <- data.frame(target_id=selected,marker_for=vapply(ix,function(j)paste(marker_for[[j]],collapse=';'),character(1)),b[ix,,drop=FALSE],check.names=FALSE)
  write.table(output,file.path(outdir,paste0('brain_',tolower(dataset),'_selected.hg19.tsv')),sep='\t',row.names=FALSE,quote=FALSE,na='')
  write.table(do.call(rbind,counts),file.path(outdir,paste0('brain_',tolower(dataset),'_selection.tsv')),sep='\t',row.names=FALSE,quote=FALSE)
  cat(dataset,':',nrow(output),'selected CpGs from',length(common),'complete reference rows\n')
  rm(e,sig,dm,b,p,common,marker_for,output);gc()
}
