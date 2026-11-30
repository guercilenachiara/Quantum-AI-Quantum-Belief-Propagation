/* Pauli-trajectory simulator (state vector) of a circuit of one-qubit gates and CNOTs.
   After every CNOT, with probability p, one of the 15 non-identity Pauli pairs is applied.
   Usage: t <gates file> <p> <trajectories> <seed>. Prints 10 batches of the probabilities of
   register x with register y = 0 (work qubits traced out). Compiled and called by trajectories.py. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <complex.h>
#include <stdint.h>
typedef double complex C;
static uint64_t s; static double u(){s+=0x9E3779B97F4A7C15ULL;uint64_t z=s;z=(z^(z>>30))*0xBF58476D1CE4E5B9ULL;z=(z^(z>>27))*0x94D049BB133111EBULL;z^=z>>31;return (z>>11)*0x1.0p-53;}
static int q; static long N; static C*v;
static void one(int w,const double*m){long st=1L<<(q-1-w);double*f=(double*)v;for(long i=0;i<N;i+=2*st)for(long j=i;j<i+st;j++){long k=j+st;double a=f[2*j],b=f[2*j+1],c=f[2*k],d=f[2*k+1];
 f[2*j]=m[0]*a-m[1]*b+m[2]*c-m[3]*d;f[2*j+1]=m[0]*b+m[1]*a+m[2]*d+m[3]*c;f[2*k]=m[4]*a-m[5]*b+m[6]*c-m[7]*d;f[2*k+1]=m[4]*b+m[5]*a+m[6]*d+m[7]*c;}}
static void cx(int c,int t){long a=1L<<(q-1-c),b=1L<<(q-1-t);for(long i=0;i<N;i++)if((i&a)&&!(i&b)){C x=v[i];v[i]=v[i|b];v[i|b]=x;}}
static void pauli(int w,int p){long b=1L<<(q-1-w);if(!p)return;for(long i=0;i<N;i++)if(!(i&b)){C x=v[i],y=v[i|b];if(p==1){v[i]=y;v[i|b]=x;}else if(p==2){v[i]=-I*y;v[i|b]=I*x;}else v[i|b]=-y;}}
int main(int ac,char**av){FILE*f=fopen(av[1],"r");double p=atof(av[2]);int T=atoi(av[3]);s=strtoull(av[4],0,10);int n,G;fscanf(f,"%d %d %d",&q,&n,&G);N=1L<<q;v=malloc(N*sizeof(C));
int*k=malloc(G*4),*a=malloc(G*4),*b=malloc(G*4);double*m=calloc(G,64);for(int g=0;g<G;g++){fscanf(f,"%d %d %d",k+g,a+g,b+g);if(!k[g])for(int i=0;i<8;i++)fscanf(f,"%lf",m+8*g+i);}
int B=10;long X=1L<<n;for(int bt=0;bt<B;bt++){double*o=calloc(X,8);for(int t=0;t<T/B;t++){memset(v,0,N*sizeof(C));v[0]=1;for(int g=0;g<G;g++){if(!k[g])one(a[g],m+8*g);else{cx(a[g],b[g]);if(u()<p){int e=1+(int)(u()*15);pauli(a[g],e/4);pauli(b[g],e%4);}}}
 for(long x=0;x<X;x++)for(long w=0;w<(1L<<(q-2*n));w++){C z=v[((x<<n)<<(q-2*n))|w];o[x]+=creal(z)*creal(z)+cimag(z)*cimag(z);}}
 for(long x=0;x<X;x++)printf("%.9g ",o[x]/(T/B));puts("");}return 0;}
