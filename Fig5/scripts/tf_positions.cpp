// Index CpG probabilities by the same primary alignment number as cpg_reads.cpp.
// The Python reader verifies all per-read state counts before using this index.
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

struct Call {
    uint32_t read, pos;
    uint8_t chr, m, h, pad;
};
static_assert(sizeof(Call)==12);

int main(int argc,char **argv){
    if(argc!=4)return 1;
    samFile* file=sam_open(argv[1],"r");
    if(!file)return 2;
    hts_set_threads(file,2);
    auto hdr=sam_hdr_read(file);
    auto fa=fai_load(argv[2]);
    if(!hdr||!fa)return 3;
    ofstream out(argv[3],ios::binary);
    map<int,int> chr;
    for(int i=1;i<=22;i++){
        int id=sam_hdr_name2tid(hdr,("chr"+to_string(i)).c_str());
        if(id<0)return 4;
        chr[id]=i;
    }
    int last=-1,ret;
    string dna;
    bam1_t* b=bam_init1();
    auto state=hts_base_mod_state_alloc();
    uint32_t id=0;
    while((ret=sam_read1(file,hdr,b))>=0){
        const int tid=b->core.tid;
        if(!chr.count(tid)||b->core.flag&3844||b->core.qual<20)continue;
        if(last!=tid){
            if(tid<last)return 5;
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
        int q=0,r=start;
        vector<int> map_query(b->core.l_qseq,-1);
        string bases(bam_endpos(b)-start,'-');
        for(unsigned k=0;k<b->core.n_cigar;k++){
            int type=bam_cigar_type(bam_cigar_op(cigar[k])), n=bam_cigar_oplen(cigar[k]);
            if(type==3){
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
            const Call record{id,(uint32_t)cytosine,(uint8_t)chr[tid],(uint8_t)a,(uint8_t)d,0};
            out.write(reinterpret_cast<const char*>(&record),sizeof(record));
        }
        if(n<0)return 9;
        ++id;
    }
    if(ret < -1 || id==0)return 10;
    hts_base_mod_state_free(state);bam_destroy1(b);sam_hdr_destroy(hdr);sam_close(file);fai_destroy(fa);
    out.close();
    if(!out)return 11;
    cerr<<id<<" primary autosomal molecules viewed\n";
}
