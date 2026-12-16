# GEO wraps the original compressed RDS in an additional gzip envelope.
args<-commandArgs(trailingOnly=TRUE)
x<-readRDS(args[1]);meta<-as.data.frame(x@metadata);meta$barcode<-rownames(meta)
stopifnot(nrow(meta)>1000,all(c('type','barcode','cg_cov') %in% names(meta)))
write.table(meta,args[2],sep='\t',quote=FALSE,row.names=FALSE)
m<-x@genomeMatrices[['high_dmr_pct']]
stopifnot(ncol(m)==nrow(meta),all(as.matrix(m)>=0 | is.na(as.matrix(m))),all(as.matrix(m)<=100 | is.na(as.matrix(m))))
f<-gzfile(args[3],'wt');write.table(data.frame(region=rownames(m),m,check.names=FALSE),f,sep='\t',quote=FALSE,row.names=FALSE,na='NA');close(f)
cat('Exported',nrow(meta),'published reference-cell annotations\n')
