// Read tab- or space-delimited modkit bedMethyl. One row per dyad in the output.
// For paired m/h records the other-modification field must equal the partner's count.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>
#include <zlib.h>

struct Index {int32_t chr,pos,index;};
using Counts=std::array<uint16_t,3>;
void require(bool b,const char* s) {if(!b) throw std::runtime_error(s);}
int main(int argc,char** argv) {
    require(argc==6,"index input.gz output sites paired");
    std::vector<Index> bychr[23];
    std::ifstream idx(argv[1],std::ios::binary);
    Index key;
    while(idx.read(reinterpret_cast<char*>(&key),sizeof(key))) bychr[key.chr].push_back(key);
    require(!bychr[22].empty(),"missing coordinate index");
    std::vector<Counts> counts(atoi(argv[4]));
    const bool paired=atoi(argv[5]);
    gzFile f=gzopen(argv[2],"rb");
    require(f,"cannot open input");
    gzbuffer(f,1<<20);
    char buf[4096];
    long rows=0,kept=0,pairedRows=0,sites=0,raw=0;
    int pending=-1,oldChr=0,oldN=0,oldM=0,oldH=0;
    size_t cursors[23]={};
    while(gzgets(f,buf,sizeof(buf))) {
        if(strncmp(buf,"chr",3)) continue;
        char* end;
        int chr=strtol(buf+3,&end,10);
        if(chr<1||chr>22||(*end!=' '&&*end!='\t')) continue;
        char* fields[14];
        char* p=end;
        for(int k=1;k<=13;k++){
            while(*p=='\t'||*p==' ') ++p;
            fields[k]=p;
            while(*p&&*p!=' '&&*p!='\t') ++p;
        }
        require(*fields[13],"malformed input");
        int pos=atoi(fields[1])-(*fields[5]=='-');
        const int n=atoi(fields[9]),mod=atoi(fields[11]),normal=atoi(fields[12]),other=atoi(fields[13]);
        require(mod+normal+other==n,"inconsistent valid-call total");
        if(*fields[3]=='h'){
            require(paired&&pending==-1,"unexpected h row");
            pending=pos; oldChr=chr; oldN=n; oldM=other; oldH=mod;
            continue;
        }
        require(*fields[3]=='m',"unknown modification");
        if(paired) {
            require(pending==pos&&oldChr==chr&&oldN==n&&oldM==mod&&oldH==other,"inconsistent m/h pair");
            pending=-1;
            ++pairedRows;
        } else require(!other,"missing partner");
        if(!n)continue;
        ++rows;
        raw+=n;
        const auto &v=bychr[chr];
        auto &i=cursors[chr];
        if(i&&v[i-1].pos>=pos) i=std::lower_bound(v.begin(),v.end(),pos,[](const Index& a,int b){return a.pos<b;})-v.begin();
        while(i<v.size()&&v[i].pos<pos)++i;
        if(i==v.size()||v[i].pos!=pos) continue;
        auto &r=counts[v[i].index];
        if(!r[0]) ++sites;
        require(r[0]+n<65536,"uint16 overflow");
        r[0]+=n; r[1]+=mod; r[2]+=other;
        kept+=n;
    }
    require(gzeof(f)&&gzclose(f)==Z_OK&&pending==-1&&kept>0,"truncated or empty");
    std::ofstream out(argv[3],std::ios::binary);
    out.write(reinterpret_cast<char*>(counts.data()),counts.size()*sizeof(Counts));
    require(out.good(),"short write");
    printf("%ld\t%ld\t%ld\t%ld\t%ld\n",rows,pairedRows,sites,raw,kept);
}
