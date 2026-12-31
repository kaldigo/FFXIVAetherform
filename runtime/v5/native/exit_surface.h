// First intersection along the exterior direction of a worn panel.
#include "contact.h"
extern "C" __declspec(dllexport) int escape(T *body,int n,P *sites,P *dirs,int count,double limit,double *dist,int *index) {
    if (n<=0||count<0||!isfinite(limit)||limit<=0.)return -1;
    try {
        Tree tree(body,n);
        for (int i=0;i<count;i++) {
            const P p=sites[i],d=dirs[i];
            Box bounds;bounds.add(p);bounds.add(p+d*limit);
            for(int k=0;k<3;k++){bounds.l[k]-=.00001;bounds.h[k]+=.00001;}
            double best=limit;
            int id=-1;
            auto hit=[&](int j){
                double f=intersect(body[j],p,d,-1e-8);
                if(f>.00001&&(f<best||(f==best&&j<id))){best=f;id=j;}
            };
            tree.visit(bounds,hit);
            dist[i]=best;index[i]=id;
        }
        return 0;
    }catch(...){return -2;}
}
