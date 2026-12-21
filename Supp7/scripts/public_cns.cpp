// Accumulate downloaded hg19 CpG summaries at intact dyads on the GRCh38 grid.
// A legacy single modification column cannot resolve hydroxymethylcytosine.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>
#include <zlib.h>
struct Site { int32_t chr, start, motif, region; };
void require(bool ok,const char *message) { if(!ok) throw std::runtime_error(message); }
int main(int argc,char**argv) {
    require(argc==6,"index file kind site_count output");
    std::ifstream input(argv[1],std::ios::binary);
    std::vector<Site> genome[23];
    Site s;
    while(input.read(reinterpret_cast<char*>(&s),sizeof(s))) genome[s.chr].push_back(s);
    const bool grouped=std::string(argv[3])=="GSE280038";
    const int n=std::atoi(argv[4]);
    std::vector<std::array<int64_t,2>> tally(n+2);
    size_t pointers[23]={};
    gzFile src=gzopen(argv[2],"rb");
    require(src,"input missing");
    gzbuffer(src,1<<20);
    char line[16384];
    int64_t eligible=0,kept=0,other=0;
    while(gzgets(src,line,sizeof(line))) {
        if(std::strncmp(line,"chr",3)!=0) continue;
        char *p;
        int chr=std::strtol(line+3,&p,10);
        if(chr<1||chr>22||*p!='\t') continue;
        const int last=grouped?5:10;
        char *fields[11]={};
        for(int k=1;k<=last;k++){
            require(p&&*p=='\t',"invalid record");
            fields[k]=++p;
            if(k<last)p=strchr(p,'\t');
        }
        int pos=std::atoi(fields[1]);
        if(grouped && (std::atoi(fields[3])!=1||std::atoi(fields[2])!=pos)){++other;continue;}
        if(!grouped && *fields[3]!='m'){++other;continue;}
        int count=std::atoi(fields[grouped?4:9]);
        if(count<=0)continue;
        int modified=grouped?std::atoi(fields[5]):std::lround(std::atof(fields[10])*count/100.);
        require(modified>=0&&modified<=count,"out of range");
        ++eligible;
        if(!grouped && *fields[5]=='-')--pos;
        auto &v=genome[chr];
        auto &i=pointers[chr];
        if(i&&v[i-1].start>=pos)i=std::lower_bound(v.begin(),v.end(),pos,[](Site x,int p){return x.start<p;})-v.begin();
        while(i<v.size()&&v[i].start<pos)++i;
        if(i==v.size()||v[i].start!=pos)continue;
        ++kept;
        for(int j:{v[i].motif,v[i].region}) if(j>=0){
            require(j<n+2,"index outside table");
            tally[j][0]+=count; tally[j][1]+=modified;
        }
    }
    require(gzeof(src)&&gzclose(src)==Z_OK,"compressed stream damaged");
    std::ofstream out(argv[5],std::ios::binary);
    out.write(reinterpret_cast<char*>(tally.data()),sizeof(tally[0])*tally.size());
    require(out.good(),"could not write tally");
    std::printf("%ld %ld %ld\n",long(eligible),long(kept),long(other));
}
