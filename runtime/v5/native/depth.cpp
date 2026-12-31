#include <cmath>
#include <algorithm>
#include <vector>
#include <array>
#include <cstdint>
using namespace std;
namespace depth {
struct V{
 double x,y,z;
 V operator-(V b)const{return{x-b.x,y-b.y,z-b.z};}
 double dot(V b)const{return x*b.x+y*b.y+z*b.z;}
 V cross(V b)const{return{y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
 V normalized()const{double t=sqrt(max(1.e-20,dot(*this)));return{x/t,y/t,z/t};}
};
struct T{V a,b,c;};
struct Pixel{float z=-1.e9;int face=-1;
#ifdef AF_FRONT_TIES
 double rank=-1.e9;
#endif
};
struct Hit{float view,x,y,cloth,skin,distance,height,cosine,component,u,v;};
struct Grid{
 int W,H,x0,y0;
 double gap;
 V right,up,look;
 V view(V p){return {right.dot(p)/gap-x0,up.dot(p)/gap-y0,look.dot(p)};}
 V direction(V p){return {right.dot(p),up.dot(p),look.dot(p)};}
 // A fit needs only the connected regions reachable from the intersection
 // sites. Keep original frame coordinates, face order and scanline arithmetic.
 static constexpr int side=24;
 struct Cell {Pixel cloth,skin;float back=-1.e9f;bool marked=false;};
 struct Bin {int first=-1,offset=-1;};
 struct Entry {int face,next;};
 int cols;
 vector<Bin> bins;
 vector<Entry> queue;
 vector<Cell> pixels;
 const T *cloth=nullptr,*skin=nullptr;
 bool dense;
 vector<V> norms;
 vector<int> todo;
 Grid(V l,int w,int h,int x,int y,double size,bool full=false): W(w),H(h),x0(x),y0(y),gap(size),look(l),cols((w+side-1)/side),bins(cols*((h+side-1)/side)),dense(full){
  right=V{0,1,0}.cross(l).normalized();up=l.cross(right);todo.reserve(256);
  if(full)pixels.resize(w*h);
 }
 void draw(const T* mesh,int n,bool body=false,int tile=-1,int face=-1){
  if(body)skin=mesh;else cloth=mesh;
  // Insert in reverse order to replay the native triangle order in a bin.
  for(int index=tile<0?n-1:face;index>=(tile<0?0:face);--index){
   int j=dense?n-1-index:index;
   const T& t=mesh[j];V a=view(t.a),b=view(t.b),c=view(t.c),e=b-a,f=c-a;
   double det=e.x*f.y-e.y*f.x;
   if(abs(det)<1.e-10)continue;
   int lo=max(0,(int)ceil(min({a.x,b.x,c.x})-1.e-8)),hi=min(W-1,(int)floor(max({a.x,b.x,c.x})+1.e-8));
   int bot=max(0,(int)ceil(min({a.y,b.y,c.y})-1.e-8)),top=min(H-1,(int)floor(max({a.y,b.y,c.y})+1.e-8));
   if(lo>hi||bot>top)continue;
   if(!dense&&tile<0){
    for(int y=bot/side;y<=top/side;y++)for(int x=lo/side;x<=hi/side;x++){
     Bin& b=bins[y*cols+x];queue.push_back({body?~j:j,b.first});b.first=(int)queue.size()-1;
    }
    continue;
   }
   int x0=0,y0=0,stride=W,base=0;
   if(tile>=0){
    x0=(tile%cols)*side;y0=(tile/cols)*side;stride=side;base=bins[tile].offset;
    hi=min(hi,x0+side-1);bot=max(bot,y0);top=min(top,y0+side-1);
   }
   for(int y=bot;y<=top;y++){
    double u=((lo-a.x)*f.y-(y-a.y)*f.x)/det,v=((y-a.y)*e.x-(lo-a.x)*e.y)/det;
    for(int x=lo;x<=hi;x++,u+=f.y/det,v-=e.y/det){
     if(x<x0||u<-1.e-8||v<-1.e-8||u+v>1.00000001)continue;
     double z=a.z+e.z*u+f.z*v;
     auto& cell=pixels[base+(y-y0)*stride+x-x0];
     auto& p=body?cell.skin:cell.cloth;
     if(body && det<0)cell.back=max(cell.back,(float)z);
#ifdef AF_FRONT_TIES
     // A double-sided panel can have both windings at the same position.
     // Compare ranks at the same precision and prefer the facing side
     // inside the native round-trip tolerance. Preserve the measured depth.
     const double rank=z+(det>0?.001:0.);
     if(rank>p.rank){p.rank=rank;p.z=(float)z;p.face=j;}
#else
     if(z>p.z){p.z=(float)z;p.face=j;}
#endif
    }
   }
  }
 }
 Cell& at(int t){
  if(dense)return pixels[t];
  int x=t%W,y=t/W,k=(y/side)*cols+x/side;
  auto& b=bins[k];
  if(b.offset<0){
   b.offset=(int)pixels.size();pixels.resize(b.offset+side*side);
   for(int i=b.first;i>=0;i=queue[i].next){
    int j=queue[i].face;
    if(j<0)draw(skin,0,true,k,~j);else draw(cloth,0,false,k,j);
   }
  }
  return pixels[b.offset+(y%side)*side+x%side];
 }
 bool eligible(int t,int n){
  auto& cell=at(t);
  auto C=cell.cloth,S=cell.skin;
  if(C.face<0||S.face<0||cell.marked)return false;
  double d=S.z-C.z;
  return d>.002&&d<60&&C.z>cell.back-.005&&norms[C.face].z>.025&&norms[S.face+n].z>.025;
 }
 void seed(V p,int n){
  // Require the intersection to be close to the front of both depth buffers.
  V a=view(p);
  int x=round(a.x),y=round(a.y); int radius=2;
  for(int j=max(0,y-radius);j<=min(y+radius,H-1);j++)
  for(int i=max(0,x-radius);i<=min(x+radius,W-1);i++){
   int t=j*W+i;
   if(!eligible(t,n))continue;
   auto& cell=at(t);
   if(abs(cell.skin.z-a.z)>4.*gap+.5||abs(cell.cloth.z-a.z)>4.*gap+.5)continue;
   cell.marked=true;todo.push_back(t);
  }
 }
 void fill(int n){
  for(size_t h=0;h<todo.size();h++){
   int t=todo[h],x=t%W,y=t/W;
   if(x<=0||y<=0||x+1==W||y+1==H)continue;
   Cell here=at(t);
   for(int u:{t-W,t-1,t+1,t+W}){
    if(!eligible(u,n))continue;
    auto& cell=at(u);
    if(abs(here.skin.z-cell.skin.z)>3.5*gap+.25||abs(here.cloth.z-cell.cloth.z)>3.5*gap+.25)continue;
    cell.marked=true;todo.push_back(u);
   }
  }
 }
};
extern "C" __declspec(dllexport) int expose(T* A,int n,T* B,int m,V* sites,int ns,V* dirs,int nv,double gap,Hit* result,int capacity){
 int count=0;
 if(!ns)return 0;
 for(int j=0;j<nv;j++){
  V look=dirs[j],right=V{0,1,0}.cross(look).normalized(),up=look.cross(right);
  int x0=1000000,y0=1000000,x1=-x0,y1=-y0;
  for(int i=0;i<ns;i++){
   int x=round(right.dot(sites[i])/gap),y=round(up.dot(sites[i])/gap);
   x0=min(x,x0);y0=min(y,y0);x1=max(x,x1);y1=max(y,y1);
  }
  int r=ceil(75./gap);
  Grid g(look,x1-x0+1+2*r,y1-y0+1+2*r,x0-r,y0-r,gap);
  g.norms.reserve(n+m);
  for(int i=0;i<n+m;i++){
   const T& t=i<n?A[i]:B[i-n];
   g.norms.push_back(g.direction((t.b-t.a).cross(t.c-t.a).normalized()));
  }
  g.queue.reserve((n+m)*3);
  g.draw(A,n);g.draw(B,m,true);
  for(int i=0;i<ns;i++)g.seed(sites[i],n);
  g.fill(n);
  for(int t:g.todo){
   Pixel c=g.at(t).cloth,s=g.at(t).skin;
   int x=t%g.W,y=t/g.W;
   V cn=g.norms[c.face],sn=g.norms[n+s.face];
   double d=s.z-c.z;
   if(count<capacity){
    T a=A[c.face];V p=g.view(a.a),e=g.view(a.b)-p,f=g.view(a.c)-p;
    double det=e.x*f.y-e.y*f.x;
    double u=((x-p.x)*f.y-(y-p.y)*f.x)/det,v=((y-p.y)*e.x-(x-p.x)*e.y)/det;
    result[count]={(float)j,(float)((x+g.x0)*gap),(float)((y+g.y0)*gap),(float)c.face,(float)s.face,(float)d,(float)(d*cn.z),(float)cn.dot(sn),0.f,(float)u,(float)v};
   }
   count++;
  }
 }
 return count;
}

extern "C" __declspec(dllexport) void diagram(T* A,int n,T* B,int m,V* dir,double gap,int w,int h,int x0,int y0,float *out){
 Grid g(dir[0],w,h,x0,y0,gap,true);
 g.draw(A,n);g.draw(B,m,true);
 for(int i=0;i<w*h;i++){
  Pixel c=g.at(i).cloth,s=g.at(i).skin;
  out[i*4]=c.face;out[i*4+1]=c.z;out[i*4+2]=s.face;out[i*4+3]=s.z;
 }
}
} // namespace depth
