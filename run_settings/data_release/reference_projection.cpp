// Local processed derivatives for archive review. No bases are copied from an input read.
// The separate depth track counts aligned bases at their original positions.
#include <htslib/faidx.h>
#include <htslib/sam.h>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using std::string;
using std::vector;
constexpr int BIN = 100000;
constexpr uint16_t EXCLUDE = BAM_FUNMAP | BAM_FSECONDARY | BAM_FQCFAIL | BAM_FDUP | BAM_FSUPPLEMENTARY;

void check(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}

struct Genome {
    vector<string> names;
    vector<int> lengths;
    vector<vector<int64_t>> bases;
    faidx_t *fa = nullptr;
    int current = -1;
    string ref;

    explicit Genome(const char *path) {
        fa = fai_load3(path, nullptr, nullptr, 0);
        check(fa, "Indexed reference required");
        for (int i = 1; i <= 22; ++i) {
            string chr = "chr" + std::to_string(i);
            int n = faidx_seq_len(fa, chr.c_str());
            check(n > 0, "Missing reference autosome");
            names.push_back(chr);
            lengths.push_back(n);
            bases.emplace_back((n + BIN - 1) / BIN, 0);
        }
    }
    ~Genome() { fai_destroy(fa); }

    string header() const {
        string s = "@HD\tVN:1.6\tSO:coordinate\n";
        for (int i=0; i<22; i++)
            s += "@SQ\tSN:" + names[i] + "\tLN:" + std::to_string(lengths[i]) + "\n";
        return s + "@CO\tReference projection for coverage only. Sequence is synthetic. No original base qualities.\n";
    }

    void load(int tid) {
        if (current == tid) return;
        hts_pos_t len = 0;
        char *p = faidx_fetch_seq64(fa, names.at(tid).c_str(), 0, lengths.at(tid)-1, &len);
        check(p && len == lengths[tid], "Reference fetch failed");
        ref.assign(p, len);
        free(p);
        for (char &base : ref) {
            base = seq_nt16_str[seq_nt16_table[static_cast<uint8_t>(base)]];
            if (base!='A' && base!='C' && base!='G' && base!='T') base='N';
        }
        current = tid;
    }

    void add(int tid, int64_t pos, int64_t end) {
        while (pos < end) {
            int k = pos / BIN;
            int64_t stop = std::min<int64_t>(end, (k+1)*BIN);
            bases[tid].at(k) += stop - pos;
            pos = stop;
        }
    }

    void write_depth(const char *path) {
        std::ofstream f(path);
        f << "chrom\tstart\tend\taligned_bases\n";
        for (int t=0;t<22;++t)
            for (int k=0;k<int(bases[t].size());++k)
                f << names[t] << '\t' << k*BIN << '\t' << std::min(lengths[t],(k+1)*BIN)
                  << '\t' << bases[t][k] << '\n';
        f.close();
        check(bool(f), "Cannot save the depth table");
    }
};

int main(int argc, char **argv) {
    try {
        const bool verify = argc == 4 && string(argv[1]) == "verify";
        check(verify || (argc == 6 && string(argv[1]) == "project"),
              "Usage: project ref.fa input.bam output.bam bins.tsv OR verify ref.fa output.bam");
        Genome genome(argv[2]);
        auto in = sam_open(argv[3], "rb");
        check(in && hts_set_threads(in,2)==0, "Cannot open BAM");
        auto h = sam_hdr_read(in);
        check(h, "BAM header required");
        string expected = genome.header();
        auto hdr = sam_hdr_parse(expected.size(), expected.c_str());
        check(hdr, "Header creation failed");
        vector<int> indices(sam_hdr_nref(h), -1);
        for (int i=0; i<22; ++i) {
            int id = sam_hdr_name2tid(h,genome.names[i].c_str());
            check(id>=0 && sam_hdr_tid2len(h,id)==genome.lengths[i], "Autosome assembly mismatch");
            indices.at(id) = i;
        }
        samFile *out = nullptr;
        if (verify) {
            check(sam_hdr_length(h)==expected.size() &&
                  string(sam_hdr_str(h),sam_hdr_length(h))==expected, "Unexpected header metadata");
        } else {
            out = sam_open(argv[4],"wb2");
            check(out && hts_set_threads(out,3)==0 && sam_hdr_write(out,hdr)>=0, "Cannot create output");
        }
        bam1_t *b = bam_init1(), *clean = bam_init1();
        check(b && clean, "Out of memory");
        uint64_t records=0, kept=0, total=0;
        int last_tid=-1, rc=0;
        hts_pos_t last_pos=-1;
        while((rc=sam_read1(in,h,b))>=0) {
            ++records;
            auto &c=b->core;
            int tid = c.tid < 0 ? -1 : indices.at(c.tid);
            if (!verify && (tid<0 || (c.flag & EXCLUDE) || c.qual<20)) continue;
            check(tid>=0 && c.pos>=0 && (tid>last_tid || (tid==last_tid && c.pos>=last_pos)),
                  "Unsorted or invalid alignment");
            last_tid=tid;
            last_pos=c.pos;
            genome.load(tid);
            auto cigar=bam_get_cigar(b);
            string name = "r" + std::to_string(kept+1);
            if (verify) {
                check(c.flag==0 && c.qual==255 && c.mtid==-1 && c.mpos==-1 && c.isize==0 &&
                      c.n_cigar==1 && c.l_qseq>0 && c.pos+c.l_qseq<=genome.lengths[tid] &&
                      cigar[0]==bam_cigar_gen(static_cast<uint32_t>(c.l_qseq),BAM_CMATCH) &&
                      bam_get_l_aux(b)==0 && name==bam_get_qname(b), "Unexpected alignment metadata");
                auto q=bam_get_qual(b), s=bam_get_seq(b);
                for (int j=0; j<c.l_qseq; ++j)
                    check(q[j]==255 && seq_nt16_str[bam_seqi(s,j)]==genome.ref[c.pos+j],
                          "Nonreference base or original quality in derivative");
                total+=c.l_qseq;
            } else {
                int64_t start=c.pos;
                int64_t bases=0, query=0;
                for (uint32_t i=0; i<c.n_cigar; ++i) {
                    int op=bam_cigar_op(cigar[i]), n=bam_cigar_oplen(cigar[i]);
                    check(op <= BAM_CDIFF && n>0, "Unsupported CIGAR operation");
                    if (bam_cigar_type(op)&1) query+=n;
                    if (!(bam_cigar_type(op)&2)) continue;
                    check(start+n<=genome.lengths[tid],"Alignment exceeds reference");
                    if (op==BAM_CMATCH || op==BAM_CEQUAL || op==BAM_CDIFF) {
                        genome.add(tid,start,start+n);
                        bases+=n;
                    }
                    start+=n;
                }
                check(bases>0 && bases<(1LL<<28) && query==c.l_qseq,"Invalid aligned length");
                // Preserve aligned base count and left anchor. Collapse gaps, clips, pair links,
                // original strand, names, qualities and all optional tags, including MM and ML.
                uint32_t m=bam_cigar_gen(bases,BAM_CMATCH);
                check(bam_set1(clean,name.size(),name.c_str(),0,tid,c.pos,255,1,&m,-1,-1,0,
                               bases,genome.ref.data()+c.pos,nullptr,0)>=0, "Cannot create projection");
                check(sam_write1(out,hdr,clean)>=0,"BAM write failed");
                total+=bases;
            }
            ++kept;
        }
        check(rc==-1 && kept>0, "Truncated input or no qualifying reads");
        check(sam_close(in)==0,"Input close failed");
        if (out) {
            check(sam_close(out)==0,"Output close failed");
            genome.write_depth(argv[5]);
        }
        bam_destroy1(b);bam_destroy1(clean);
        sam_hdr_destroy(h);sam_hdr_destroy(hdr);
        std::cout << records << '\t' << kept << '\t' << total << '\n';
        return 0;
    } catch(const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
