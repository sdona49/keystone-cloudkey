// 4 rows x 16 columns, 7-bit inputs (+-63) by 6-bit weights (+-31): 16 products fit in 16 bits, so widen once per 16 steps
#include <arm_neon.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
#define STEP "vld1.8 {d0-d1},[%[b]:128]!\n vld1.8 {d2[]},[%[a]]!\n vld1.8 {d3[]},[%[a]]!\n vld1.8 {d4[]},[%[a]]!\n vld1.8 {d5[]},[%[a]]!\n" \
 "vmlal.s8 q8,d0,d2\n vmlal.s8 q9,d1,d2\n vmlal.s8 q10,d0,d3\n vmlal.s8 q11,d1,d3\n vmlal.s8 q12,d0,d4\n vmlal.s8 q13,d1,d4\n vmlal.s8 q14,d0,d5\n vmlal.s8 q15,d1,d5\n"
#define WID(x,lo,hi) "vld1.32 {d4-d7},[%[o]:128]\n vaddw.s16 q2,q2," lo "\n vaddw.s16 q3,q3," hi "\n vst1.32 {d4-d7},[%[o]:128]!\n"
static void kernel(const int8_t*a,const int8_t*b,int k,int32_t*o){
  memset(o,0,256);
  for(;k>0;k-=16){int32_t*p=o;
    __asm__ volatile("pld [%[b],#256]\n pld [%[b],#320]\n pld [%[a],#128]\n vmov.i16 q8,#0\n vmov.i16 q9,#0\n vmov.i16 q10,#0\n vmov.i16 q11,#0\n vmov.i16 q12,#0\n vmov.i16 q13,#0\n vmov.i16 q14,#0\n vmov.i16 q15,#0\n"
    STEP STEP STEP STEP "pld [%[b],#320]\n" STEP STEP STEP STEP "pld [%[b],#320]\n" STEP STEP STEP STEP "pld [%[b],#320]\n" STEP STEP STEP STEP
    WID(,"d16","d17") WID(,"d18","d19") WID(,"d20","d21") WID(,"d22","d23") WID(,"d24","d25") WID(,"d26","d27") WID(,"d28","d29") WID(,"d30","d31")
    :[a]"+r"(a),[b]"+r"(b),[o]"+r"(p)::"memory","q0","q1","q2","q3","q8","q9","q10","q11","q12","q13","q14","q15");}
}
static int M=152,K=1024,N=1024,TH=4;static int8_t*A,*B;static volatile int sink;
static void*work(void*v){int id=(int)(intptr_t)v;int32_t o[64] __attribute__((aligned(32)));
  for(int n=id;n<N/16;n+=TH)for(int m=0;m<M;m+=4){kernel(A+m*K,B+n*16*K,K,o);sink+=o[5];}return 0;}
static int MODE;static void*longwork(void*v){int id=(int)(intptr_t)v;int32_t o[64] __attribute__((aligned(32)));intptr_t c=0;double e=now()+2;
  int8_t*a=aligned_alloc(64,4*K),*b=aligned_alloc(64,16*K);memcpy(a,A,4*K);memcpy(b,B,16*K);
  while(now()<e)for(int n=id;n<N/16;n+=TH){if(MODE==0){for(int i=0;i<8;i++){kernel(a,b,K,o);c++;}}else for(int m=0;m<M;m+=4){kernel(A+m*K,MODE==1?b:B+n*16*K,K,o);c++;}sink+=o[5];}return(void*)c;}
int main(){A=aligned_alloc(64,M*K);B=aligned_alloc(64,N*K);
  for(int i=0;i<M*K;i++)A[i]=rand()%127-63;for(int i=0;i<N*K;i++)B[i]=rand()%63-31;
  int32_t o[64] __attribute__((aligned(32)));kernel(A,B,K,o);int bad=0;
  for(int m=0;m<4;m++)for(int n=0;n<16;n++){int s=0;for(int k=0;k<K;k++)s+=A[4*k+m]*B[16*k+n];bad+=s!=o[16*m+n];}
  printf("wrong: %d\n",bad);
  {double t=now(),e;int r=0;do{kernel(A,B,K,o);r++;e=now()-t;}while(e<1);printf("one core, in cache: %.2f GMAC/s\n",r*64.0*K/e/1e9);}
  for(int mode=0;mode<3;mode++)for(TH=1;TH<=4;TH++){MODE=mode;double t=now();pthread_t p[4];for(intptr_t i=0;i<TH;i++)pthread_create(p+i,0,longwork,(void*)i);double mac=0;for(int i=0;i<TH;i++){void*r;pthread_join(p[i],&r);mac+=(intptr_t)r*64.0*K;}
    printf("%s %d threads: %.2f GMAC/s\n",mode==0?"in L1":mode==1?"inputs 152 rows from L2":"weights streamed, 152 rows",TH,mac/(now()-t)/1e9);}
  char c[64]={0};FILE*f=fopen("/sys/devices/system/cpu/online","r");if(f){fgets(c,64,f);printf("cores online after: %s",c);}
  return 0;}
