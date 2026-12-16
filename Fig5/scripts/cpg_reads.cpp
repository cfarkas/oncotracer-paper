// Summarize individual primary alignments for nested whole-molecule sampling.
// Local read indices in the output refer only to this library, in BAM order.
#include <htslib/sam.h>
#include <htslib/faidx.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>
using namespace std;

struct Read {
    uint32_t id;
    int start;
    string bases;
};

// Every biallelic site passing in a subsample has at least two alternative
// observations in the parent BAM. Cache all such read sets, without frequencies.
void write_sites(vector<Read>& reads, const string& dna, ofstream& out, ofstream& coordinates, int chrom) {
    vector<int> mismatches;
    for (const auto& r : reads) {
        for (int i=0; i<int(r.bases.size()); ++i) {
            int pos=r.start+i;
            if (r.bases[i]!='-' && r.bases[i]!=dna[pos]) mismatches.push_back(pos);
        }
    }
    sort(mismatches.begin(),mismatches.end());
    vector<int> sites;
    for (size_t i=1; i<mismatches.size(); ++i)
        if (mismatches[i]==mismatches[i-1] && (sites.empty() || mismatches[i]!=sites.back()))
            sites.push_back(mismatches[i]);
    vector<vector<pair<uint32_t,char>>> covered(sites.size());
    for (const auto& r:reads) {
        auto it=lower_bound(sites.begin(),sites.end(),r.start);
        for (; it!=sites.end() && *it < r.start+int(r.bases.size()); ++it) {
            char base=r.bases[*it-r.start];
            if (base!='-') covered[it-sites.begin()].emplace_back(r.id,base);
        }
    }
    const string alphabet="ACGT";
    for (size_t i=0;i<sites.size();++i) {
        const auto& calls=covered[i];
        if(calls.size()<3)continue;
        char ref=dna[sites[i]];
        if(alphabet.find(ref)==string::npos)continue;
        for(char alt:alphabet){
            if(alt==ref || count_if(calls.begin(),calls.end(),[&](auto x){return x.second==alt;})<2) continue;
            char r=ref,a=alt;
            if(r=='A'||r=='G'){
                r=alphabet[3-alphabet.find(r)];
                a=alphabet[3-alphabet.find(a)];
            }
            out<<r<<a;
            coordinates<<chrom<<'\t'<<sites[i]<<'\n';
            // 0 is reference, 1 this alternate, 2 another alternate.
            for(auto [idx,b]:calls)out<<'\t'<<3ULL*idx+(b==ref?0:b==alt?1:2);
            out<<'\n';
        }
    }
    reads.clear();
}

int main(int argc,char **argv){
    if(argc!=6)return 1;
    samFile* file=sam_open(argv[1],"r");
    if(!file)return 2;
    hts_set_threads(file,2);
    auto hdr=sam_hdr_read(file);
    auto fa=fai_load(argv[2]);
    if(!hdr||!fa)return 3;
    ofstream out(argv[3]),sites(argv[4]),coordinates(argv[5]);
    map<int,int> chr;
    for(int i=1;i<=22;i++){
        int id=sam_hdr_name2tid(hdr,("chr"+to_string(i)).c_str());
        if(id<0)return 4;
        chr[id]=i;
    }
    int last=-1,ret;
    string dna;
    vector<Read> reads;
    bam1_t* b=bam_init1();
    auto state=hts_base_mod_state_alloc();
    uint32_t id=0;
    while((ret=sam_read1(file,hdr,b))>=0){
        const int tid=b->core.tid;
        if(!chr.count(tid)||b->core.flag&3844||b->core.qual<20)continue;
        if(last!=tid){
            if(tid<last)return 5;
            if(last>=0)write_sites(reads,dna,sites,coordinates,chr.at(last));
            hts_pos_t n;
            auto raw=faidx_fetch_seq64(fa,hdr->target_name[tid],0,hdr->target_len[tid]-1,&n);
            if(!raw || n!=hdr->target_len[tid])return 6;
            dna.assign(raw,n);free(raw);
            for(char& c:dna)c=toupper(c);
            last=tid;
        }
        auto qual=bam_get_qual(b);
        auto seq=bam_get_seq(b);
        auto cigar=bam_get_cigar(b);
        const int start=b->core.pos;
        int q=0,r=start,aligned=0;
        vector<int> map_query(b->core.l_qseq,-1);
        string bases(bam_endpos(b)-start,'-');
        for(unsigned k=0;k<b->core.n_cigar;k++){
            int type=bam_cigar_type(bam_cigar_op(cigar[k])), n=bam_cigar_oplen(cigar[k]);
            if(type==3){
                aligned+=n;
                for(int j=0;j<n;++j){
                    if(qual[q+j]<20||qual[q+j]==255)continue;
                    char c=seq_nt16_str[bam_seqi(seq,q+j)];
                    if(c=='A'||c=='C'||c=='G'||c=='T'){
                        bases[r+j-start]=c;
                        map_query[q+j]=r+j;
                    }
                }
            }
            if(type&1)q+=n;
            if(type&2)r+=n;
        }
        int m=0,h=0,u=0;
        if(bam_parse_basemod(b,state)<0)return 7;
        hts_base_mod changes[8];int pos,n;
        while((n=bam_next_basemod(b,state,changes,8,&pos))>0){
            if(n>8)return 8;
            const int rp=map_query.at(pos);
            int cytosine=rp-(bam_is_rev(b)?1:0);
            if(cytosine<0||cytosine+1>=int(dna.size())||dna[cytosine]!='C'||dna[cytosine+1]!='G'
               ||bases[rp-start]!=dna[rp])continue;
            int a=-1,d=-1;
            for(int j=0;j<n;j++){
                const auto& call=changes[j];
                if(call.canonical_base!='C'||call.strand!=0)continue;
                if(call.modified_base=='m')a=call.qual;
                if(call.modified_base=='h')d=call.qual;
            }
            if(a<0||d<0)continue;
            if((a+.5)/256>=.80)++m;
            else if((d+.5)/256>=.80)++h;
            else if(1-(a+d+1.)/256>=.80)++u;
        }
        if(n<0)return 9;
        out<<chr[tid]<<'\t'<<aligned<<'\t'<<m<<'\t'<<h<<'\t'<<u<<'\n';
        reads.push_back({id++,start,move(bases)});
    }
    if(ret < -1 || id==0)return 10;
    if(last>=0)write_sites(reads,dna,sites,coordinates,chr.at(last));
    hts_base_mod_state_free(state);bam_destroy1(b);sam_hdr_destroy(hdr);sam_close(file);fai_destroy(fa);
    out.close();sites.close();coordinates.close();
    if(!out||!sites||!coordinates)return 11;
    cerr<<id<<" primary autosomal molecules\n";
}
