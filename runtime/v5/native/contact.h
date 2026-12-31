#pragma once
#include <algorithm>
#include <vector>
#include <cmath>
#include <numeric>
using namespace std;
struct P{double x,y,z;double operator[](int i)const{return (&x)[i];}
P operator-(P b)const{return {x-b.x,y-b.y,z-b.z};}
P operator+(P b)const{return {x+b.x,y+b.y,z+b.z};}
P operator*(double k)const{return {x*k,y*k,z*k};}};
double dot(P a,P b){return a.x*b.x+a.y*b.y+a.z*b.z;}
P cross(P a,P b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
struct T{P a[3];};
struct Box{
 double l[3]={1e10,1e10,1e10},h[3]={-1e10,-1e10,-1e10};
 void add(P p){for(int i=0;i<3;i++){l[i]=min(l[i],p[i]);h[i]=max(h[i],p[i]);}}
 bool hit(Box const&b)const{for(int i=0;i<3;i++)if(l[i]>b.h[i]||h[i]<b.l[i])return false;return true;}
 bool ray(P p,P d)const{double a=.025,b=1e5;for(int i=0;i<3;i++){double u=(l[i]-p[i])*d[i],v=(h[i]-p[i])*d[i];a=max(a,min(u,v));b=min(b,max(u,v));}return a<=b;}
};
double intersect(T const&t,P p,P d,double eps){
 P a=t.a[1]-t.a[0],b=t.a[2]-t.a[0],u=cross(d,b);double det=dot(a,u);if(abs(det)<1e-10)return -1;
 P s=p-t.a[0]; double x=dot(s,u)/det;if(x<eps||x>1-eps)return -1;
 P q=cross(s,a);double y=dot(d,q)/det;if(y<eps||x+y>1-eps)return -1;
 return dot(b,q)/det;
}
struct Node{Box box;int lo,hi,left=-1,right=-1;};
struct Tree{
 T* t; vector<int> ids;vector<Node> nodes;vector<Box> b;vector<P> mid;
 Tree(T* in,int n):t(in),ids(n),b(n),mid(n){iota(ids.begin(),ids.end(),0);nodes.reserve(2*n);for(int j=0;j<n;j++){for(P p:t[j].a){b[j].add(p);mid[j]=mid[j]+p*(1./3);}}make(0,n);}
 int make(int l,int h){int k=nodes.size();nodes.push_back(Node{});Node& a=nodes[k];a.lo=l;a.hi=h;
 for(int i=l;i<h;i++)for(int j=0;j<3;j++){a.box.l[j]=min(a.box.l[j],b[ids[i]].l[j]);a.box.h[j]=max(a.box.h[j],b[ids[i]].h[j]);}
 if(h-l>6){int axis=0;for(int i=1;i<3;i++)if(a.box.h[i]-a.box.l[i]>a.box.h[axis]-a.box.l[axis])axis=i;
 int m=(h+l)/2;nth_element(ids.begin()+l,ids.begin()+m,ids.begin()+h,[&](int i,int j){return mid[i][axis]<mid[j][axis];});a.left=make(l,m);a.right=make(m,h);}return k;}
 bool blocked(P p,P dir,P inv,int k=0){Node&a=nodes[k];if(!a.box.ray(p,inv))return false;if(a.left>=0)return blocked(p,dir,inv,a.left)||blocked(p,dir,inv,a.right);
 for(int i=a.lo;i<a.hi;i++)if(intersect(t[ids[i]],p,dir,-1e-9)>.025)return true;return false;}
 template<class F>void visit(Box const&box,F& fn,int k=0){Node&a=nodes[k];if(!a.box.hit(box))return;if(a.left>=0){visit(box,fn,a.left);visit(box,fn,a.right);}else for(int i=a.lo;i<a.hi;i++)if(b[ids[i]].hit(box))fn(ids[i]);}
};
extern "C" __declspec(dllexport) int audit(T* c,int n,T*s,int m,P*dirs,int count,double*out,int limit){
 Tree cloth(c,n),skin(s,m);int total=0;
 for(int i=0;i<n;i++){
 auto f=[&](int j){
 P q[6];int r=0;bool ok=false;
 for(int k=0;k<2;k++){T &a=k?s[j]:c[i],&b=k?c[i]:s[j];
 for(int e=0;e<3;e++){P p=a.a[e],d=a.a[(e+1)%3]-p;double w=intersect(b,p,d,-1e-8);if(w>=0&&w<=1){q[r++]=p+d*w;if(w>1e-7&&w<1-1e-7&&intersect(b,p,d,1e-7)>0)ok=true;}}}
 if(!ok||r<2)return;double len=0;P site{};
 for(int a=0;a<r;a++)for(int b=0;b<a;b++){P d=q[a]-q[b];double h=dot(d,d);if(h>len){len=h;site=(q[a]+q[b])*.5;}}
 if(len<1e-8)return;int seen=0;
 if(len>.0025)for(int h=0;h<count;h++){P d=dirs[h],inv={1/(d.x+1e-20),1/(d.y+1e-20),1/(d.z+1e-20)};
 if(!cloth.blocked(site,d,inv)&&!skin.blocked(site,d,inv)){seen=1;break;}}
 if(total<limit){double *v=out+total*7;v[0]=i;v[1]=j;v[2]=sqrt(len);v[3]=seen;v[4]=site.x;v[5]=site.y;v[6]=site.z;}total++;
 };skin.visit(cloth.b[i],f);}
 return total;
}
