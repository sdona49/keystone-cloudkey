// cycles per instruction on the Cortex-A7 (independent registers, so this is throughput)
#include <stdio.h>
#include <time.h>
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static char buf[4096] __attribute__((aligned(64)));
#define R4(x) x x x x
#define T(name,n,body) {char*p=buf;double t=now();for(int i=0;i<200000;i++){__asm__ volatile(".syntax unified\n mov r5,%0\n" R4(R4(body)) ::"r"(p):"r5","r6","r7","r8","r9","r10","r12","cc","memory","q0","q1","q2","q3","q4","q5","q6","q7","q8","q9","q10","q11","q12","q13","q14","q15");}t=now()-t;printf("%-44s %.2f cycles each\n",name,t*1.04e9/(200000.0*16*n));}
int main(){for(int w=0;w<2;w++){
 T("vmull.s8 q,d,d",4,"vmull.s8 q8,d0,d1\nvmull.s8 q9,d0,d2\nvmull.s8 q10,d0,d3\nvmull.s8 q11,d0,d4\n")
 T("vmlal.s8 q,d,d",8,"vmlal.s8 q8,d0,d1\nvmlal.s8 q9,d0,d2\nvmlal.s8 q10,d0,d3\nvmlal.s8 q11,d0,d4\nvmlal.s8 q12,d0,d1\nvmlal.s8 q13,d0,d2\nvmlal.s8 q14,d0,d3\nvmlal.s8 q15,d0,d4\n")
 T("vpadal.s16 q,q",8,"vpadal.s16 q8,q0\nvpadal.s16 q9,q1\nvpadal.s16 q10,q2\nvpadal.s16 q11,q3\nvpadal.s16 q12,q0\nvpadal.s16 q13,q1\nvpadal.s16 q14,q2\nvpadal.s16 q15,q3\n")
 T("vpadal.s16 d,d",8,"vpadal.s16 d16,d0\nvpadal.s16 d17,d1\nvpadal.s16 d18,d2\nvpadal.s16 d19,d3\nvpadal.s16 d20,d0\nvpadal.s16 d21,d1\nvpadal.s16 d22,d2\nvpadal.s16 d23,d3\n")
 T("vmlal.s16 q,d,d[x]",8,"vmlal.s16 q8,d0,d1[0]\nvmlal.s16 q9,d0,d1[1]\nvmlal.s16 q10,d0,d1[2]\nvmlal.s16 q11,d0,d1[3]\nvmlal.s16 q12,d2,d1[0]\nvmlal.s16 q13,d2,d1[1]\nvmlal.s16 q14,d2,d1[2]\nvmlal.s16 q15,d2,d1[3]\n")
 T("vmla.s8 q,q,q",4,"vmla.s8 q8,q0,q1\nvmla.s8 q9,q0,q2\nvmla.s8 q10,q0,q3\nvmla.s8 q11,q0,q4\n")
 T("vmla.s8 d,d,d",4,"vmla.s8 d16,d0,d1\nvmla.s8 d17,d0,d2\nvmla.s8 d18,d0,d3\nvmla.s8 d19,d0,d4\n")
 T("vadd.s16 q,q,q",4,"vadd.s16 q8,q0,q1\nvadd.s16 q9,q0,q2\nvadd.s16 q10,q0,q3\nvadd.s16 q11,q0,q4\n")
 T("vaddw.s8 q,q,d",4,"vaddw.s8 q8,q8,d1\nvaddw.s8 q9,q9,d2\nvaddw.s8 q10,q10,d3\nvaddw.s8 q11,q11,d4\n")
 T("vtbl.8 d,{d},d",4,"vtbl.8 d16,{d0},d1\nvtbl.8 d17,{d0},d2\nvtbl.8 d18,{d0},d3\nvtbl.8 d19,{d0},d4\n")
 T("vtbl.8 d,{d,d},d",4,"vtbl.8 d16,{d0,d1},d4\nvtbl.8 d17,{d0,d1},d2\nvtbl.8 d18,{d0,d1},d3\nvtbl.8 d19,{d0,d1},d4\n")
 T("vmla.f32 q,q,d[x]",4,"vmla.f32 q8,q0,d2[0]\nvmla.f32 q9,q0,d2[1]\nvmla.f32 q10,q0,d3[0]\nvmla.f32 q11,q0,d3[1]\n")
 T("vfma.f32 q,q,q",4,"vfma.f32 q8,q0,q1\nvfma.f32 q9,q0,q2\nvfma.f32 q10,q0,q3\nvfma.f32 q11,q0,q4\n")
 T("vmla.f32 d,d,d[x]",4,"vmla.f32 d16,d0,d2[0]\nvmla.f32 d17,d0,d2[1]\nvmla.f32 d18,d0,d3[0]\nvmla.f32 d19,d0,d3[1]\n")
 T("vld1.8 {d}",4,"vld1.8 {d0},[r5]\nvld1.8 {d1},[r5]\nvld1.8 {d2},[r5]\nvld1.8 {d3},[r5]\n")
 T("vld1.8 {d,d}:128",4,"vld1.8 {d0-d1},[r5:128]\nvld1.8 {d2-d3},[r5:128]\nvld1.8 {d4-d5},[r5:128]\nvld1.8 {d6-d7},[r5:128]\n")
 T("vld1.8 {d-d4}:256",4,"vld1.8 {d0-d3},[r5:256]\nvld1.8 {d4-d7},[r5:256]\nvld1.8 {d0-d3},[r5:256]\nvld1.8 {d4-d7},[r5:256]\n")
 T("vldmia 8 d",1,"vldmia r5,{d0-d7}\n")
 T("vldr d",4,"vldr d0,[r5]\nvldr d1,[r5,#8]\nvldr d2,[r5,#16]\nvldr d3,[r5,#24]\n")
 T("vld1.8 {d[]}",4,"vld1.8 {d0[]},[r5]\nvld1.8 {d1[]},[r5]\nvld1.8 {d2[]},[r5]\nvld1.8 {d3[]},[r5]\n")
 T("vdup.8 d,d[x]",4,"vdup.8 d16,d0[0]\nvdup.8 d17,d0[1]\nvdup.8 d18,d0[2]\nvdup.8 d19,d0[3]\n")
 T("smlad r,r,r,r",4,"smlad r6,r7,r8,r6\nsmlad r9,r7,r8,r9\nsmlad r10,r7,r8,r10\nsmlad r12,r7,r8,r12\n")
 T("vmull.s8 + vldr pair",4,"vmull.s8 q8,d0,d1\nvldr d4,[r5]\nvmull.s8 q9,d0,d2\nvldr d5,[r5,#8]\nvmull.s8 q10,d0,d3\nvldr d6,[r5]\nvmull.s8 q11,d0,d1\nvldr d7,[r5,#8]\n")
 T("vmlal.s8 + vpadal",4,"vmlal.s8 q8,d0,d1\nvpadal.s16 q12,q0\nvmlal.s8 q9,d0,d2\nvpadal.s16 q13,q0\nvmlal.s8 q10,d0,d3\nvpadal.s16 q14,q0\nvmlal.s8 q11,d0,d1\nvpadal.s16 q15,q0\n")
 if(!w)puts("--");}
 return 0;}
