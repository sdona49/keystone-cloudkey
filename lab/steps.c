// cycles for 16 steps of the 4x16 kernel, written in different ways
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
#define M(b0,b1,a0,a1,a2,a3) "vmlal.s8 q8," b0 "," a0 "\nvmlal.s8 q9," b1 "," a0 "\nvmlal.s8 q10," b0 "," a1 "\nvmlal.s8 q11," b1 "," a1 "\nvmlal.s8 q12," b0 "," a2 "\nvmlal.s8 q13," b1 "," a2 "\nvmlal.s8 q14," b0 "," a3 "\nvmlal.s8 q15," b1 "," a3 "\n"
#define LD4 "vld1.8 {d2[]},[r6]!\nvld1.8 {d3[]},[r6]!\nvld1.8 {d4[]},[r6]!\nvld1.8 {d5[]},[r6]!\n"
#define V0 "vld1.8 {d0-d1},[r5]!\n" LD4 M("d0","d1","d2","d3","d4","d5")
#define V1 "vld1.8 {d0-d1},[r5:128]!\n" LD4 M("d0","d1","d2","d3","d4","d5")
#define V2 M("d0","d1","d2","d3","d4","d5")
#define V3 "vld1.8 {d0-d1},[r5:128]!\nvld1.32 {d6[0]},[r6]!\nvdup.8 d2,d6[0]\nvdup.8 d3,d6[1]\nvdup.8 d4,d6[2]\nvdup.8 d5,d6[3]\n" M("d0","d1","d2","d3","d4","d5")
// 2 steps: one 8-byte load of inputs, one 32-byte load of weights
#define V4 "vld1.8 {d0-d3},[r5:256]!\nvldr d7,[r6]\nadd r6,r6,#8\nvdup.8 d4,d7[0]\nvdup.8 d5,d7[1]\nvdup.8 d6,d7[2]\nvdup.8 d7,d7[3]\n" M("d0","d1","d4","d5","d6","d7") \
           "vldr d7,[r6,#-8]\nvdup.8 d4,d7[4]\nvdup.8 d5,d7[5]\nvdup.8 d6,d7[6]\nvdup.8 d7,d7[7]\n" M("d2","d3","d4","d5","d6","d7")
// loads interleaved with multiplies
#define V5 "vldr d0,[r5]\nvldr d2,[r6]\nvdup.8 d3,d2[0]\nvldr d1,[r5,#8]\nvdup.8 d4,d2[1]\nadd r5,r5,#16\nvmlal.s8 q8,d0,d3\nvdup.8 d5,d2[2]\nvmlal.s8 q9,d1,d3\nvdup.8 d6,d2[3]\nvmlal.s8 q10,d0,d4\nadd r6,r6,#4\nvmlal.s8 q11,d1,d4\nvmlal.s8 q12,d0,d5\nvmlal.s8 q13,d1,d5\nvmlal.s8 q14,d0,d6\nvmlal.s8 q15,d1,d6\n"
#define V6 "vldr d0,[r5]\nvldr d1,[r5,#8]\nadd r5,r5,#16\nldrsb r7,[r6],#1\nldrsb r8,[r6],#1\nldrsb r9,[r6],#1\nldrsb r10,[r6],#1\nvdup.8 d2,r7\nvdup.8 d3,r8\nvdup.8 d4,r9\nvdup.8 d5,r10\n" M("d0","d1","d2","d3","d4","d5")
#define R4(x) x x x x
static char *A,*B;
#define T(name,n,body) {double best=1e9;for(int z=0;z<3;z++){double t=now();for(int i=0;i<20000;i++){__asm__ volatile(".syntax unified\n mov r5,%0\nmov r6,%1\nmov r12,#16\n1:\n" body "subs r12,r12,#1\nbne 1b\n" ::"r"(B),"r"(A):"r5","r6","r7","r8","r9","r10","r12","cc","memory","q0","q1","q2","q3","q8","q9","q10","q11","q12","q13","q14","q15");}t=now()-t;if(t<best)best=t;}printf("%-40s %.1f cycles a step\n",name,best*1.04e9/(20000.0*16*n));}
int main(){A=aligned_alloc(64,8192);B=aligned_alloc(64,32768);for(int i=0;i<8192;i++)A[i]=i%60;for(int i=0;i<32768;i++)B[i]=i%30;
 T("multiplies only",16,R4(R4(V2))) T("now, unaligned",16,R4(R4(V0))) T("aligned hint",16,R4(R4(V1))) T("vld1 lane + vdup",16,R4(R4(V3))) T("two steps per load",16,R4(V4 V4)) T("interleaved",16,R4(R4(V5))) T("core registers",16,R4(R4(V6)))
 T("vmlal + dependent chain",16,R4(R4("vmlal.s8 q8,d0,d1\nvmlal.s8 q9,d0,d1\nvmlal.s8 q10,d0,d1\nvmlal.s8 q11,d0,d1\n")))
 return 0;}
