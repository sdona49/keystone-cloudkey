// micro-benchmark of int8 kernels on Cortex-A7
#include <arm_neon.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <pthread.h>
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
#define K 1024
static int8_t A[4*K] __attribute__((aligned(64))),B[8*K] __attribute__((aligned(64)));
static int32_t O[64];
// 1: c8: 2 rows x 4 cols, vmull+vmlal+vpadal
static void c8(const int8_t*a,const int8_t*b,int k,int32_t*o){
  int32x4_t s[8];for(int i=0;i<8;i++)s[i]=vdupq_n_s32(0);
  for(;k>0;k-=16){
    int8x8_t a0=vld1_s8(a),a1=vld1_s8(a+8);int8x8_t a2=vld1_s8(a+16),a3=vld1_s8(a+24);a+=32;
    for(int n=0;n<4;n++){int8x8_t b0=vld1_s8(b),b1=vld1_s8(b+8);b+=16;
      int16x8_t t=vmull_s8(a0,b0);t=vmlal_s8(t,a1,b1);s[n]=vpadalq_s16(s[n],t);
      t=vmull_s8(a2,b0);t=vmlal_s8(t,a3,b1);s[4+n]=vpadalq_s16(s[4+n],t);}
  }
  for(int i=0;i<8;i++){int32x2_t x=vadd_s32(vget_low_s32(s[i]),vget_high_s32(s[i]));o[i]=vget_lane_s32(vpadd_s32(x,x),0);}
}
// 2: 4 rows x 8 cols, vmlal.s16 by lane (gemmlowp/XNNPACK style)
static void l16(const int8_t*a,const int8_t*b,int k,int32_t*o){
  int32x4_t s[8];for(int i=0;i<8;i++)s[i]=vdupq_n_s32(0);
  for(;k>0;k-=4){
    int16x4_t r[4];for(int m=0;m<4;m++){}
    int16x8_t a01=vmovl_s8(vld1_s8(a)),a23=vmovl_s8(vld1_s8(a+8));a+=16;
    r[0]=vget_low_s16(a01);r[1]=vget_high_s16(a01);r[2]=vget_low_s16(a23);r[3]=vget_high_s16(a23);
#define ST(L) {int16x8_t w=vmovl_s8(vld1_s8(b));b+=8;int16x4_t lo=vget_low_s16(w),hi=vget_high_s16(w);\
    for(int m=0;m<4;m++){s[2*m]=vmlal_lane_s16(s[2*m],lo,r[m],L);s[2*m+1]=vmlal_lane_s16(s[2*m+1],hi,r[m],L);}}
    ST(0)ST(1)ST(2)ST(3)
  }
  for(int i=0;i<8;i++)vst1q_s32(o+4*i,s[i]);
}
// 3: c2: 3 rows x 8 cols, broadcast pairs, vmull.s8+vmlal.s8 then vpadal
static void c2(const int8_t*a,const int8_t*b,int k,int32_t*o){
  int32x4_t s[6];for(int i=0;i<6;i++)s[i]=vdupq_n_s32(0);
  for(;k>0;k-=4){
    int8x8_t b0=vld1_s8(b),b1=vld1_s8(b+8),b2=vld1_s8(b+16),b3=vld1_s8(b+24);b+=32;
    for(int m=0;m<3;m++){
      int8x8_t p=vreinterpret_s8_s16(vld1_dup_s16((const int16_t*)(a+4*m))),q=vreinterpret_s8_s16(vld1_dup_s16((const int16_t*)(a+4*m+2)));
      int16x8_t t=vmull_s8(b0,p);t=vmlal_s8(t,b2,q);s[2*m]=vpadalq_s16(s[2*m],t);
      t=vmull_s8(b1,p);t=vmlal_s8(t,b3,q);s[2*m+1]=vpadalq_s16(s[2*m+1],t);}
    a+=12;
  }
  for(int i=0;i<6;i++)vst1q_s32(o+4*i,s[i]);
}
// 4: ternary weights: 1 row group, |w|<=1, accumulate in 16 bits: 4 rows x 16 cols? here 6 rows x 8 cols by lane-dup
static void ter(const int8_t*a,const int8_t*b,int k,int32_t*o){
  int32x4_t S[12];for(int i=0;i<12;i++)S[i]=vdupq_n_s32(0);
  for(int j=0;j<k;j+=128){int16x8_t s[6];for(int m=0;m<6;m++)s[m]=vdupq_n_s16(0);
    for(int i=0;i<128;i++){int8x8_t w=vld1_s8(b);b+=8;
      s[0]=vmlal_s8(s[0],w,vld1_dup_s8(a));s[1]=vmlal_s8(s[1],w,vld1_dup_s8(a+1));s[2]=vmlal_s8(s[2],w,vld1_dup_s8(a+2));s[3]=vmlal_s8(s[3],w,vld1_dup_s8(a+3));
      a+=4; if(((i&1)==1)){} }
    for(int m=0;m<4;m++){S[2*m]=vaddw_s16(S[2*m],vget_low_s16(s[m]));S[2*m+1]=vaddw_s16(S[2*m+1],vget_high_s16(s[m]));}}
  for(int i=0;i<8;i++)vst1q_s32(o+4*i,S[i]);
}
// 5: float 4x8? 4 rows x 4 cols vmlaq_lane_f32
static float FA[4*K],FB[8*K],FO[32];
static void f32(const float*a,const float*b,int k,float*o){
  float32x4_t s[8];for(int i=0;i<8;i++)s[i]=vdupq_n_f32(0);
  for(;k>0;k--){float32x4_t b0=vld1q_f32(b),b1=vld1q_f32(b+4);b+=8;float32x2_t a0=vld1_f32(a),a1=vld1_f32(a+2);a+=4;
    s[0]=vmlaq_lane_f32(s[0],b0,a0,0);s[1]=vmlaq_lane_f32(s[1],b1,a0,0);s[2]=vmlaq_lane_f32(s[2],b0,a0,1);s[3]=vmlaq_lane_f32(s[3],b1,a0,1);
    s[4]=vmlaq_lane_f32(s[4],b0,a1,0);s[5]=vmlaq_lane_f32(s[5],b1,a1,0);s[6]=vmlaq_lane_f32(s[6],b0,a1,1);s[7]=vmlaq_lane_f32(s[7],b1,a1,1);}
  for(int i=0;i<8;i++)vst1q_f32(o+4*i,s[i]);
}
#define T(name,call,mac) {int r=0;double t=now(),e;do{for(int i=0;i<200;i++){call;__asm__ volatile(""::: "memory");}r+=200;e=now()-t;}while(e<1.0);printf("%-28s %.2f GMAC/s one core\n",name,(double)r*(mac)/e/1e9);}
int main(){for(int i=0;i<sizeof A;i++)A[i]=rand()%255-127;for(int i=0;i<sizeof B;i++)B[i]=rand()%255-127;
  T("c8 vmull/vmlal/vpadal 2x4",c8(A,B,K,O),8.0*K) T("vmlal.s16 lane 4x8",l16(A,B,K,O),32.0*K) T("c2 3x8",c2(A,B,K,O),24.0*K)
  T("ternary 4x8",ter(A,B,K,O),32.0*K) T("float 4x8",f32(FA,FB,K,FO),32.0*K) return 0;}
