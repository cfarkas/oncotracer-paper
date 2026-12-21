# Run with Rscript Supp7/factor_screen/check_fdr.R. Base R is sufficient.
folder <- dirname(normalizePath(sub("--file=", "", grep("^--file=", commandArgs(), value=TRUE))))
read_screen <- function(name) read.delim(file.path(folder, paste0(name, ".tsv")), quote="", check.names=FALSE)
verify <- function(p, q, method="BH") {
    stopifnot(length(p)==length(q), all(is.finite(p)), all(p>=0), all(p<=1))
    stopifnot(max(abs(p.adjust(p, method=method)-q)) < 1e-8)
}
for (source in c("contrasts", "public_B_ALL")) {
    a <- read_screen(source)
    verify(a$p, a$q)
    verify(c(a$p_near, a$p_distant), c(a$q_near, a$q_distant))
}
d <- read_screen("contrasts")
s <- read_screen("positions")
verify(s$p, s$q)
verify(s$p, s$q_BY, "BY")
verify(c(s$p,d$p), c(s$q_joint,s$q_interaction_joint[s$position=="near"]))
h <- read_screen("contact_tests")
verify(h$p,h$q)
u <- read_screen("panel_tests")
for (f in unique(u$family)) {
    z <- u[u$family==f,]
    if (f=="Region screen") {
        z <- read_screen("../position_results/domain_scan")
        verify(z$p,z$q_BH)
    } else {
        stopifnot(all(nrow(z)==z$n_tests))
        verify(z$p,z$q)
    }
}
# Verify the contrasts also match study-by-material fixed effects.
profiles <- read_screen("display_profiles")
for (r in split(read_screen("display_effects"),1:8)) {
    g <- profiles[profiles$symbol==r$symbol,]
    fit <- lm(g[[r$position]] ~ I(subtype=="ALL") + interaction(study,tissue), data=g)
    stopifnot(abs(coef(fit)[2]-r$difference) < 1e-8)
}
cat("Base R confirmed BH, BY, the joint family, public subset, Hi-C, region scan and eight adjusted effects.\n")

# Recreate permutation tests from the displayed profiles. The main screen
# permutes within study and specimen, while the local domain concordance
# permutes the nine whole profiles without stratification.
tails <- function(g, y, observed_p) {
    blocks <- split(seq_len(nrow(g)), interaction(g$study,g$tissue, drop=TRUE))
    observed <- 0
    pieces <- list()
    for (ix in blocks) {
        status <- g$subtype[ix]=="ALL"
        if (all(status) || !any(status)) next
        v <- y[ix] - mean(y[ix])
        observed <- observed + sum(v[status])
        if (sum(status) > sum(!status)) {
            status <- !status
            v <- -v
        }
        pieces[[length(pieces)+1]] <- colSums(matrix(v[combn(length(ix),sum(status))], nrow=sum(status)))
    }
    pieces <- pieces[order(lengths(pieces),decreasing=TRUE)]
    big <- sort(pieces[[1]])
    rest <- Reduce(function(u,v) as.vector(outer(u,v,"+")),pieces[-1],init=0)
    # Use the same numerical tie tolerance as the exact enumeration.
    cut <- max(abs(observed)-1e-9,0)
    left <- findInterval(-cut-rest,big)
    right <- length(big) - findInterval(cut-rest,big,left.open=TRUE)
    n <- as.double(length(big))*length(rest)
    p <- if (cut==0) 1 else sum(left+right)/n
    stopifnot(length(observed_p)==1, round(observed_p*n)==round(p*n))
}
meta <- read_screen("../position_results/spatial_profiles")
meta <- subset(meta, reference=="Insulation Strong" & weighting=="Calls" & mark=="5mC" & subtype!="Control")
stopifnot(nrow(meta)==46, !anyDuplicated(meta$unit))
include <- meta$study=="GSE280090" & meta$group %in% c("B-ALL","AML")
stopifnot(sum(include)==36)
subset_tests <- read_screen("public_B_ALL")
effects <- read_screen("display_effects")
for (i in seq_len(nrow(effects))) {
    r <- effects[i,]
    g <- profiles[profiles$symbol==r$symbol,]
    stopifnot(all(g$profile==seq_len(nrow(meta))),all(meta$subtype==g$subtype),
              all(meta$study==g$study), all(meta$tissue==g$tissue))
    tails(g, g[[r$position]], r$p)
    subtest <- subset(subset_tests,matrix==r$matrix & mark=="5mC" & track==r$track & design==r$design)
    tails(g[include,],g[[r$position]][include],subtest[[paste0("p_",r$position)]])
    local <- g[g$study=="This Study",]
    tails(local,local[[r$position]],r$local_p)
    if (r$position=="near") {
        p <- subset(d,matrix==r$matrix & mark=="5mC" & track==r$track & design==r$design)$p
        tails(g,g$near-g$distant,p)
    }
}
# Ascertain each donor contributes exactly once to each Hi-C comparison.
ins <- read_screen("insulation")
for (i in seq_len(nrow(h))) {
    r <- h[i,]
    g <- ins[ins$symbol==r$symbol & ins$series==r$series,]
    stopifnot(anyDuplicated(g$donor)==0)
    delta <- function(y,z) mean(y[z])-mean(y[!z])
    observed <- g$group==r$first
    y <- g$near_minus_distant
    null <- combn(seq_along(y), sum(observed), function(idx) delta(y,seq_along(y)%in%idx))
    stopifnot(length(null)==r$assignments,abs(delta(y,observed)-r$delta_log2)<1e-8)
    stopifnot(abs(mean(abs(null)>=abs(delta(y,observed))-1e-9)-r$p)<1e-8)
}
e <- read_screen("../source_data/by_person")
e <- subset(e,design=="GM12878 20 kb" & method=="Pooled" & mark=="5mC")
w <- wilcox.test(e$difference,mu=0,exact=TRUE)
stopifnot(nrow(e)==16, sum(e$difference<0)==14, abs(w$p.value-subset(u,family=="Primary" & display=="True")$p)<1e-9)
stopifnot(abs(binom.test(38,38)$p.value-subset(u,family=="Public" & display=="True")$p)<1e-14)
f <- subset(read_screen("../source_data/example_AML_methylation"),gene=="EBF1")
for (mark in c("5mC","5hmC")) {
    y <- if (mark=="5mC") f$m_pct else f$h_pct
    tails(f,y,subset(u,family=="AML loci" & test==paste("EBF1 /",mark))$p)
}
g <- read_screen("../position_results/example_profiles")
tails(g,g$gap_5hmC,subset(u,family=="Region screen")$p)
heat <- subset(read_screen("../source_data/blood_tad_heatmap"),study=="This Study")
for (m in c("5mC","5hmC")) {
    rows <- subset(heat,mark==m)
    vals <- xtabs(centered ~ unit + hg19, data=rows)
    label <- rows$subtype[match(rownames(vals),rows$unit)]=="ALL"
    direction <- sign(rows$external_delta[match(colnames(vals),rows$hg19)])
    matches <- function(index) sum(direction*(colMeans(vals[index,])-colMeans(vals[-index,]))>0)
    null <- combn(nrow(vals), sum(label), matches)
    stopifnot(length(null)==84, matches(which(label))==if(m=="5mC") 47 else 54)
    stopifnot(sum(null>=matches(which(label)))==3)
}
cat("Recomputed displayed methylation and contact tests for A-H from profile-level data.\n")

