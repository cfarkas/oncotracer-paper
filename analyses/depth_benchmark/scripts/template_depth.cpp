// Twelve random thinnings of a coordinate-sorted Illumina library. The name hash
// ties both mates. Counts are computed on the subsample, never on the full BAM.
#include <htslib/sam.h>
#include <htslib/faidx.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <map>
#include <unordered_map>
#include <vector>
#include <string>
#include <cmath>
using namespace std;
constexpr int R=12;
uint64_t mix(uint64_t x) {
    x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
    x=(x^(x>>27))*0x94d049bb133111ebULL;
    return x^(x>>31);
}
uint64_t hash_name(const char* s){
    uint64_t x=14695981039346656037ULL;
    for(;*s;s++) x=(x^uint8_t(*s))*1099511628211ULL;
    return mix(x);
}
uint64_t key(uint64_t id,int r){return mix(id+0x9e3779b97f4a7c15ULL*(r+1));}
struct Fragment {uint64_t id; int length=0; uint16_t keep=0;};
struct Read {int id,chr,start,len; string bases;};
int main(int argc,char**argv){
    if(argc!=3)return 1;
    auto file=sam_open(argv[1],"r"); if(!file)return 2;
    hts_set_threads(file,3);
    auto hdr=sam_hdr_read(file); auto fa=fai_load(argv[2]); if(!fa||!hdr)return 3;
    map<int,int> autosome;
    array<long,22> lengths{};
    long size=0;
    for(int i=0;i<22;i++){
        int tid=sam_hdr_name2tid(hdr,("chr"+to_string(i+1)).c_str());
        if(tid<0)return 4;
        autosome[tid]=i;
        size+=(lengths[i]=hdr->target_len[tid]);
    }
    // Prefilter each independent uniform order at 2.4%, then stop each
    // sorted prefix at the nearest complete template to 0.03x.
    vector<Fragment> fragments;
    unordered_map<uint64_t,int> idx;
    array<vector<int>,R> orders;
    array<vector<Read>,22> reads;
    bam1_t* b=bam_init1();int ret;
    while((ret=sam_read1(file,hdr,b))>=0){
        if(b->core.flag&3844||b->core.qual<20||!autosome.count(b->core.tid))continue;
        uint64_t id=hash_name(bam_get_qname(b));
        int mask=0;
        for(int r=0;r<R;r++)if(key(id,r)<.024*UINT64_MAX)mask|=1<<r;
        if(!mask)continue;
        auto [it,fresh]=idx.emplace(id,int(fragments.size()));
        int f=it->second;
        if(fresh){
            fragments.push_back({id});
            for(int r=0;r<R;r++)if(mask&(1<<r))orders[r].push_back(f);
        }
        auto qual=bam_get_qual(b);auto seq=bam_get_seq(b);auto cigar=bam_get_cigar(b);
        int pos=b->core.pos,ref=0,q=0,len=0,chr=autosome.at(b->core.tid);
        string bases(bam_endpos(b)-pos,'-');
        for(unsigned k=0;k<b->core.n_cigar;k++){
            int type=bam_cigar_type(bam_cigar_op(cigar[k])),n=bam_cigar_oplen(cigar[k]);
            if(type==3){
                len+=n;
                for(int j=0;j<n;j++){
                    if(qual[q+j]<20||qual[q+j]==255)continue;
                    char c=seq_nt16_str[bam_seqi(seq,q+j)];
                    if(c=='A'||c=='C'||c=='G'||c=='T')bases[ref+j]=c;
                }
            }
            if(type&1)q+=n;
            if(type&2)ref+=n;
        }
        fragments[f].length+=len;
        reads[chr].push_back({f,chr,pos,len,move(bases)});
    }
    if(ret < -1)return 5;
    idx.clear();
    long goal=lround(.03*size);
    for(int r=0;r<R;r++){
        vector<pair<uint64_t,int>> ord;
        for(int f:orders[r])ord.emplace_back(key(fragments[f].id,r),f);
        sort(ord.begin(),ord.end());
        long bp=0;int count=0;
        for(auto [unused,f]:ord){
            int n=fragments[f].length;
            if(abs(goal-bp-n)>abs(goal-bp))break;
            fragments[f].keep|=1<<r;bp+=n;count++;
        }
        if(count==int(ord.size())||abs(bp-goal)>500)return 6;
        cout<<r<<"\t"<<size<<"\t"<<bp<<"\t"<<count;
        array<long,22> chrom{};
        for(int c=0;c<22;c++){
            for(auto &a:reads[c])if(fragments[a.id].keep&(1<<r))chrom[c]+=a.len;
            cout<<"\t"<<chrom[c];
        }
        cout<<"\n";
    }
    // Cache only sites that could pass the same depth and alternate-support
    // criteria as the ONT spectrum. Overlapping mates vote once per template.
    string dna="ACGT"; array<map<string,int>,R> spectrum;
    for(int c=0;c<22;c++){
        hts_pos_t n;
        auto raw=faidx_fetch_seq64(fa,("chr"+to_string(c+1)).c_str(),0,lengths[c]-1,&n);
        if(!raw||n!=lengths[c])return 7;
        for(int i=0;i<n;i++)raw[i]=toupper(raw[i]);
        vector<int> mm,sites;
        for(auto &a:reads[c])if(fragments[a.id].keep)
            for(int j=0;j<int(a.bases.size());j++)
                if(a.bases[j]!='-'&&a.bases[j]!=raw[j+a.start])mm.push_back(j+a.start);
        sort(mm.begin(),mm.end());
        for(size_t i=1;i<mm.size();i++)if(mm[i]==mm[i-1]&&(sites.empty()||sites.back()!=mm[i]))sites.push_back(mm[i]);
        vector<map<int,char>> base(sites.size());
        for(auto &a:reads[c])if(fragments[a.id].keep){
            for(auto it=lower_bound(sites.begin(),sites.end(),a.start);it!=sites.end()&&*it<a.start+int(a.bases.size());it++){
                char b=a.bases[*it-a.start];if(b=='-')continue;
                auto &call=base[it-sites.begin()][a.id];
                if(!call)call=b;
                else if(call!=b)call='-';
            }
        }
        for(size_t i=0;i<sites.size();i++){
            char ref=raw[sites[i]];if(dna.find(ref)==string::npos)continue;
            for(int r=0;r<R;r++){
                int depth=0,alt_n=0;char alt=0;
                for(auto [f,s]:base[i])if(s!='-'&&(fragments[f].keep&(1<<r))){
                    depth++;
                    if(s!=ref){if(alt&&s!=alt){depth=0;break;}alt=s;alt_n++;}
                }
                if(depth<3||alt_n<2)continue;
                string s{ref,alt};
                if(ref=='A'||ref=='G')for(char& b:s)b=dna[3-dna.find(b)];
                spectrum[r][s]++;
            }
        }
        free(raw);reads[c].clear();
    }
    for(int r=0;r<R;r++){
        cout<<r;
        for(string k:{"CA","CG","CT","TA","TC","TG"})cout<<"\t"<<spectrum[r][k];
        cout<<"\n";
    }
    bam_destroy1(b);sam_hdr_destroy(hdr);sam_close(file);fai_destroy(fa);
}
