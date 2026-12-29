// nbench PARAM BIN C H W THREADS RUNS MODE [in.raw out_prefix]   MODE: fp32 | bf16 | fp16 | int8(auto)
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <algorithm>
#include <string>
#include <vector>
#include "benchmark.h"
#include "net.h"
#include "cpu.h"
int main(int c, char** v) {
    if (c < 9) return 2;
    int C = atoi(v[3]), H = atoi(v[4]), W = atoi(v[5]), T = atoi(v[6]), R = atoi(v[7]);
    std::string mode = v[8];
    ncnn::set_cpu_powersave(0); ncnn::set_omp_num_threads(T);
    ncnn::PoolAllocator blob, work;  // must outlive net and every Mat
    ncnn::Net net;
    net.opt.num_threads = T; net.opt.blob_allocator = &blob; net.opt.workspace_allocator = &work;
    net.opt.use_bf16_storage = mode == "bf16";
    net.opt.use_fp16_storage = net.opt.use_fp16_packed = mode == "fp16";
    net.opt.use_fp16_arithmetic = false;
    double t = ncnn::get_current_time();
    if (net.load_param(v[1]) || net.load_model(v[2])) { printf("LOAD FAILED\n"); return 1; }
    double load = ncnn::get_current_time() - t;
    ncnn::Mat in(W, H, C);
    std::vector<float> raw((size_t)C * H * W);
    if (c > 9) { FILE* f = fopen(v[9], "rb"); if (!f || fread(raw.data(), 4, raw.size(), f) != raw.size()) return 3; fclose(f); }
    else for (size_t i = 0; i < raw.size(); i++) raw[i] = (float)((i * 2654435761u >> 8) & 0xffff) / 65536.f;
    for (int q = 0; q < C; q++) memcpy(in.channel(q), &raw[(size_t)q * H * W], (size_t)H * W * 4);
    std::vector<double> ts; std::vector<ncnn::Mat> outs;
    for (int r = 0; r < R; r++) {
        t = ncnn::get_current_time();
        ncnn::Extractor ex = net.create_extractor();
        ex.input(net.input_names()[0], in); outs.clear();
        for (const char* n : net.output_names()) { ncnn::Mat o; if (ex.extract(n, o)) { printf("RUN FAILED\n"); return 1; } outs.push_back(o); }
        ts.push_back(ncnn::get_current_time() - t);
    }
    if (c > 10) for (size_t k = 0; k < outs.size(); k++) {
        FILE* f = fopen((std::string(v[10]) + std::to_string(k)).c_str(), "wb");
        for (int q = 0; q < outs[k].c; q++) for (int y = 0; y < outs[k].h; y++) fwrite(outs[k].channel(q).row(y), 4, outs[k].w, f);
        fclose(f);
    }
    double first = ts[0]; std::sort(ts.begin(), ts.end()); rusage u; getrusage(RUSAGE_SELF, &u);
    const char* b = strrchr(v[1], '/');
    printf("{\"m\":\"%s\",\"ep\":\"ncnn-%s\",\"th\":%d,\"load\":%.2f,\"best\":%.3f,\"med\":%.3f,\"first\":%.3f,\"rss\":%ld}\n",
           b ? b + 1 : v[1], v[8], T, load / 1e3, ts[0] / 1e3, ts[ts.size() / 2] / 1e3, first / 1e3, u.ru_maxrss / 1024);
}
