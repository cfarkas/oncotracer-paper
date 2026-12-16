args<-commandArgs(trailingOnly=TRUE);job<-jsonlite::fromJSON(args[1]);root<-job$root
.libPaths(c(file.path(root,'benchmark/Rlib'),.libPaths()))
suppressPackageStartupMessages({library(MASS);library(quadprog);library(e1071);library(nnls);library(foreach);library(robustbase)})
raw<-file.path(root,'raw_data/methylome_atlases')
source(file.path(raw,'epidish/R/epidish.R'))
for(f in c('alts.R','tuningBIC.R','fardeep.R'))source(file.path(raw,'fardeep/R',f))
# Fix native single-column matrix dropping; numerical expressions are unchanged.
fardeep_text<-paste(deparse(fardeep),collapse='\n')
for(old in c('Y[order(rownames(Y)), ]','Y[YinX, ]')){
 stopifnot(grepl(old,fardeep_text,fixed=TRUE))
 fardeep_text<-gsub(old,sub(', ]',', , drop = FALSE]',old,fixed=TRUE),fardeep_text,fixed=TRUE)
}
fardeep_single<-eval(parse(text=fardeep_text))
source(file.path(raw,'methylresolver/R/MethylResolver.R'))
# Preserve every numerical statement in the published MethylResolver function.
# Replace only its one-worker socket setup/cleanup with sequential foreach.
text<-paste(deparse(MethylResolver),collapse='\n')
stopifnot(grepl('snow::makeCluster(cores)',text,fixed=TRUE),grepl('doSNOW::registerDoSNOW(cl)',text,fixed=TRUE))
text<-gsub('snow::makeCluster(cores)','NULL',text,fixed=TRUE)
text<-gsub('doSNOW::registerDoSNOW(cl)','foreach::registerDoSEQ()',text,fixed=TRUE)
text<-gsub('snow::stopCluster(cl)','invisible(NULL)',text,fixed=TRUE)
stopifnot(grepl('methylMix[overlappingCpGs, ]',text,fixed=TRUE))
text<-gsub('methylMix[overlappingCpGs, ]','methylMix[overlappingCpGs, , drop = FALSE]',text,fixed=TRUE)
MethylResolver_sequential<-eval(parse(text=text))
A<-as.matrix(read.delim(job$reference,check.names=FALSE,row.names=1));M<-as.matrix(read.delim(gzfile(job$methylated),check.names=FALSE));N<-as.matrix(read.delim(gzfile(job$total),check.names=FALSE))
scenario<-read.delim(job$scenarios,check.names=FALSE,stringsAsFactors=FALSE)
stopifnot(nrow(M)==nrow(N),ncol(M)==ncol(N),ncol(M)==nrow(A),nrow(M)==nrow(scenario))
original_labels<-colnames(A);colnames(A)<-make.names(colnames(A),unique=TRUE)
results<-list();warnings_out<-list();counter<-0
fit_one<-function(method,a,y){
 rownames(a)<-paste0('m',seq_len(nrow(a)));ym<-matrix(y,ncol=1,dimnames=list(rownames(a),'mixture'))
 if(method=='EpiDISH_RPC')return(as.numeric(epidish(ym,a,method='RPC',maxit=100)$estF[1,]))
 if(method=='EpiDISH_CP')return(as.numeric(epidish(ym,a,method='CP',constraint='equality')$estF[1,]))
 if(method=='EpiDISH_CBS')return(as.numeric(epidish(ym,a,method='CBS')$estF[1,]))
 if(method=='FARDEEP')return(as.numeric(fardeep_single(a,ym,permn=0,QN=FALSE,intercept=FALSE,lognorm=FALSE)$relative.beta[1,]))
 if(method=='MethylResolver_LTS075'){
  prefix<-paste0('mr_',Sys.getpid(),'_',counter);path<-paste0(tempdir(),'/');out<-paste0(path,prefix,'.txt')
  on.exit(unlink(out),add=TRUE)
  invisible(capture.output(MethylResolver_sequential(methylMix=ym,methylSig=1-a,betaPrime=FALSE,outputPath=path,outputName=prefix,doPar=FALSE,alpha=.75,absolute=FALSE)))
  tab<-read.delim(out,check.names=FALSE,row.names=1);return(as.numeric(tab[1,colnames(a),drop=TRUE]))
 }
 stop('Unknown R method')
}
for(i in seq_len(nrow(M))){
 ix<-N[i,]>0;a<-A[ix,,drop=FALSE];y<-M[i,ix]/N[i,ix]
 for(method in job$methods){
  counter<-counter+1;set.seed(job$seed+i);warn<-character();error<-'';start<-proc.time()[3]
  fit<-tryCatch(withCallingHandlers({
   if(nrow(a)<ncol(a)+2||qr(cbind(1,a))$rank<ncol(a))stop('Insufficient independent observed markers')
   f<-suppressMessages(fit_one(method,a,y));if(length(f)!=ncol(a)||any(!is.finite(f))||any(f < -1e-6)||abs(sum(f)-1)>1e-5)stop('Invalid fraction vector')
   pmax(f,0)/sum(pmax(f,0))
  },warning=function(w){warn<<-c(warn,conditionMessage(w));invokeRestart('muffleWarning')}),error=function(e){error<<-conditionMessage(e);rep(NA_real_,ncol(A))})
  options(warn=0)
  row<-data.frame(scenario_index=i-1,method=method,status=if(nchar(error))'failed' else 'completed',error=error,warnings=paste(unique(warn),collapse=';'),seconds=proc.time()[3]-start,stringsAsFactors=FALSE)
  for(j in seq_along(original_labels))row[[paste0('f',j-1)]]<-fit[j]
  results[[length(results)+1]]<-row
 }
 if(i%%20==0)cat(job$sample,job$atlas,'R scenarios',i,'/',nrow(M),'\n')
}
write.table(do.call(rbind,results),job$output,sep='\t',quote=TRUE,row.names=FALSE,na='NA')
