// Where was this exact point on the garment visible in the original model?
#include "contact.h"
extern "C" __declspec(dllexport) int views(T *cloth, int n, T *skin, int m,
    P *points, P *normals, int count, P *dirs, int nv, unsigned char *out) {
    if(n<=0 || m<=0 || count<0 || nv<=0) return -1;
    try {
        Tree a(cloth,n), b(skin,m);
        for(int j=0;j<nv;j++) {
            P d=dirs[j], inv={1/(d.x+1e-20),1/(d.y+1e-20),1/(d.z+1e-20)};
            for(int k=0;k<count;k++) {
                // Respect both sides of a double-sided panel. Preserve
                // orientation separately so curved hems can be diagnosed.
                unsigned char flag=dot(normals[k],d)>.025?0:1;
                if(a.blocked(points[k],d,inv)) flag|=2;
                if(b.blocked(points[k],d,inv)) flag|=4;
                out[k*nv+j]=flag;
            }
        }
        return 0;
    } catch(...) {return -2;}
}
