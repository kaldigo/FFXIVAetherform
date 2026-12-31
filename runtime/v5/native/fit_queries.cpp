// The same boxes, segment intersections and visibility rays as the paired audit.
// Compile with /O2 /fp:precise. No fast math or contraction at a shared edge.
#include "contact.h"
using namespace std;
struct Surface {
 vector<T> data;
 Tree tree;
 Surface(T* a,int n):data(a,a+n),tree(data.data(),n){}
};
extern "C" __declspec(dllexport) Surface* build_surface(T* a,int n){
 try{return n>0?new Surface(a,n):nullptr;}catch(...){return nullptr;}
}
extern "C" __declspec(dllexport) void free_surface(Surface* b){delete b;}
double distance2(const Box& b,P p){
 double s=0;
 for(int i=0;i<3;i++){double d=max(0.,max(b.l[i]-p[i],p[i]-b.h[i]));s+=d*d;}
 return s;
}
double closest(P p,const T& t,P& bc){
 const P *a=t.a;
 P v=a[1]-a[0],w=a[2]-a[0],d=p-a[0];
 double vv=dot(v,v),vw=dot(v,w),ww=dot(w,w),dv=dot(d,v),dw=dot(d,w);
 double den=vv*ww-vw*vw,best=INFINITY;
 if(den>1e-20){
  double u=(dv*ww-dw*vw)/den,z=(dw*vv-dv*vw)/den;
  bc={1.-u-z,u,z};
  if(bc.x>=0 && u>=0 && z>=0){
   P dif=p-(a[0]*bc.x+a[1]*u+a[2]*z);best=dot(dif,dif);
  }
 }
 for(int k=0;k<3;k++){
  int j=(k+1)%3;
  P e=a[j]-a[k];
  double x=min(1.,max(0.,dot(p-a[k],e)/max(dot(e,e),1e-30)));
  P diff=p-(a[k]+e*x);
  double ds=dot(diff,diff);
  if(ds<best){best=ds;bc=k==0?P{1.-x,x,0}:k==1?P{0,1.-x,x}:P{x,0,1.-x};}
 }
 return sqrt(best);
}
struct Search{
 const Tree& t;
 P p,bc{};
 double best=INFINITY,reach=INFINITY;
 int face=-1;
 bool tie=false;
 const int* order;
 int count;
 int rank(int id){
  for(int i=0;i<count;i++)if(id==order[i])return i;
  return count;
 }
 void visit(int k){
  const auto& a=t.nodes[k];
  if(a.left>=0){
   int l=a.left,r=a.right;
   double dl=distance2(t.nodes[l].box,p),dr=distance2(t.nodes[r].box,p);
   if(dl>dr){swap(l,r);swap(dl,dr);}
   if(dl<=reach)visit(l);
   if(dr<=reach)visit(r);
   return;
  }
  for(int i=a.lo;i<a.hi;i++){
   int j=t.ids[i];if(distance2(t.b[j],p)>reach)continue;
   P b{};double val=closest(p,t.t[j],b);
   if(val<best){best=val;face=j;bc=b;tie=false;reach=(val+1e-8)*(val+1e-8);}
   else if(val==best){
    tie=true;int u=rank(j),v=rank(face);
    if(u<v||(u==v&&j<face)){face=j;bc=b;}
   }
  }
 }
};
extern "C" __declspec(dllexport) void nearest(Surface* s,P* x,int n,double* d,int* f,P* bary,unsigned char* ties,int* order,int width){
 for(int i=0;i<n;i++){
  Search q{s->tree,x[i]};q.count=width;q.order=width?order+i*width:nullptr;
  q.visit(0);d[i]=q.best;f[i]=q.face;bary[i]=q.bc;ties[i]=q.tie;
 }
}
// One cloth hierarchy per proposal. Static body nodes survive all iterations.
// Test each unordered cloth pair once, retaining the original edge order.
extern "C" __declspec(dllexport) int contacts_once(T* c,int n,Surface* body,P* dirs,int count,double* out,int limit){
 try{
  Tree cloth(c,n);int total=0;
  vector<P> inverse(count);
  for(int j=0;j<count;j++){P d=dirs[j];inverse[j]={1/(d.x+1e-20),1/(d.y+1e-20),1/(d.z+1e-20)};}
  for(int i=0;i<n;i++){
   auto check=[&](int j){
    if(j<=i)return;
    const T& a=c[i];const T& b=j<n?c[j]:body->tree.t[j-n];
    P q[6];int r=0;bool ok=false;
    for(int k=0;k<2;k++){
     const T &u=k?b:a,&v=k?a:b;
     for(int e=0;e<3;e++){
      P p=u.a[e],dir=u.a[(e+1)%3]-p;
      double w=intersect(v,p,dir,-1e-8);
      if(w>=0&&w<=1){
       q[r++]=p+dir*w;
       if(!ok&&w>1e-7&&w<1-1e-7&&intersect(v,p,dir,1e-7)>0)ok=true;
      }
     }
    }
    if(!ok||r<2)return;
    double len=0;P site{};
    for(int k=0;k<r;k++)for(int l=0;l<k;l++){
     P d=q[k]-q[l];double h=dot(d,d);
     if(h>len){len=h;site=(q[k]+q[l])*.5;}
    }
    if(len<1e-8)return;
    int seen=0;
    if(len>.0025)for(int k=0;k<count;k++){
     if(!cloth.blocked(site,dirs[k],inverse[k])&&(!body||!body->tree.blocked(site,dirs[k],inverse[k]))){seen=1;break;}
    }
    if(total<limit){
     double* v=out+7*total;v[0]=i;v[1]=j;v[2]=sqrt(len);v[3]=seen;v[4]=site.x;v[5]=site.y;v[6]=site.z;
    }
    total++;
   };
   cloth.visit(cloth.b[i],check);
   if(body){auto other=[&](int k){check(k+n);};body->tree.visit(cloth.b[i],other);}
  }
  return total;
 }catch(...){return -1;}
}

#include "material_view.h"
#include "exit_surface.h"
