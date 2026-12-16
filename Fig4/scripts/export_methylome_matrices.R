args<-commandArgs(trailingOnly=TRUE);root<-normalizePath(args[1]);dest<-args[2]
dir.create(dest,recursive=TRUE,showWarnings=FALSE)
suppressPackageStartupMessages(library(SummarizedExperiment))
records<-list()
export<-function(id,x,family,domain,source,definition='methylated_fraction',hierarchy='flat'){
 stopifnot(is.matrix(x)||is.data.frame(x));x<-as.matrix(x);storage.mode(x)<-'double'
 out<-data.frame(marker_id=rownames(x),x,check.names=FALSE,row.names=NULL)
 write.table(out,file.path(dest,paste0(id,'.tsv')),sep='\t',row.names=FALSE,quote=FALSE)
 records[[length(records)+1]]<<-data.frame(id=id,source_family=family,domain=domain,source=source,definition=definition,hierarchy=hierarchy,rows=nrow(x),columns=ncol(x),stringsAsFactors=FALSE)
}
base<-file.path(root,'raw_data/methylome_atlases')
for(name in c('cent12CT.m','cent12CT450k.m','centBloodSub.m','centDHSbloodDMC.m','centEpiFibFatIC.m','centEpiFibIC.m','centUniLIFE.m')){
 source<-file.path(base,'epidish/data',paste0(name,'.rda'));e<-new.env();load(source,e);x<-e[[name]]
 family<-if(grepl('12CT|UniLIFE',name))'salas2022' else if(grepl('BloodSub|DHSblood',name))'reinius2012' else 'epidish_tissue'
 domain<-if(grepl('EpiFib',name))'pan_tissue' else 'blood'
 export(paste0('epidish_',sub('.m$','',name)),x,family,domain,source)
}
e<-new.env();source<-file.path(base,'methylresolver/data/MethylSig.rda');load(source,e)
# The published signature is explicitly beta-prime = 1 - methylation beta.
export('methylresolver_immune11',1-e$MethylSig,'methylresolver2020','blood',source,'Converted published beta-prime to methylated_fraction')
e<-new.env();source<-file.path(base,'hibed/data/HiBED_Libraries.rda');load(source,e)
for(name in names(e$HiBED_Libraries))export(paste0('hibed_',name),assay(e$HiBED_Libraries[[name]]),'hibed','CNS',source,hierarchy=name)
source<-file.path(base,'methatlas/reference_atlas.csv');raw_moss<-read.csv(source,check.names=FALSE);x<-as.matrix(raw_moss[,-1]);rownames(x)<-raw_moss[,1]
export('moss2018_selected',x,'moss2018','pan_tissue',source)
# The full panel is retained as an input resource, not counted as an independent atlas.
source<-file.path(base,'coordinates/EPIC_hg19_Locations.rda');e<-new.env();load(source,e)
probes<-unique(unlist(lapply(list.files(dest,pattern='[.]tsv$',full.names=TRUE),function(f)read.delim(f,check.names=FALSE)[,1])))
loc<-as.data.frame(e$Locations);found<-intersect(probes,rownames(loc))
write.table(data.frame(marker_id=found,loc[found,,drop=FALSE],check.names=FALSE),file.path(dest,'probe_coordinates_hg19.tsv'),sep='\t',quote=FALSE,row.names=FALSE)
write.table(do.call(rbind,records),file.path(dest,'matrix_inventory.tsv'),sep='\t',quote=FALSE,row.names=FALSE)
cat('Exported',length(records),'native matrix layers and',length(found),'probe coordinates\n')
