using System.Numerics;
using System.Text.Json;
using Proteus.Services;

namespace Aetherform.Geometry;

// Compact horizontal sections, indexed by depth below the waist and azimuth.
// All dimensions are millimetres in the common body space, before racial bake.
public static class LayerDrape
{
    // Small allowance for motion and the loss of local clearance during smoothing.
    const float ClearanceMarginMm=3f;
    const int Rays=64, Rows=32, Count=Rays*Rows, WaistRows=6;
    public const int AlternateProfileLength=Count*4;
    static readonly Vector2[] Directions=Enumerable.Range(0,Rays)
        .Select(i=>new Vector2(MathF.Cos(i*MathF.Tau/Rays),MathF.Sin(i*MathF.Tau/Rays))).ToArray();
    record Draw(Vector3[] P,int[] Faces,int Offset,int Stride,SecondSkinWriter.VElem Field,int Mesh,bool Skin,int[]? WithoutWaist);
    static Draw[] Read(byte[] bytes)
    {
        var src=SecondSkinWriter.Parse(bytes);
        var list=new List<Draw>();
        int waist=Array.IndexOf(src.AttrNames,"atr_kod");
        for(int m=src.Lod0MeshIndex;m<src.Lod0MeshIndex+src.Lod0MeshCount;m++)
        {
            int h=src.MeshStart+36*m,first=BitConverter.ToInt32(bytes,h+16);
            var f=src.Decls[m].First(e=>e.Usage==0);
            int start=src.Vb+BitConverter.ToInt32(bytes,h+20+4*f.Stream)+f.Offset,stride=bytes[h+32+f.Stream];
            var p=new Vector3[BitConverter.ToUInt16(bytes,h)];
            var v=new float[4];
            for(int i=0;i<p.Length;i++)
            {
                SecondSkinWriter.ReadTyped(bytes,start+i*stride,f.Type,v);
                p[i]=1000*new Vector3(v[0],v[1],v[2]);
            }
            var faces=new int[BitConverter.ToInt32(bytes,h+4)];
            for(int i=0;i<faces.Length;i++)faces[i]=BitConverter.ToUInt16(bytes,src.Ib+2*(first+i));
            // An equipped top can hide the waistband submeshes of the lower
            // piece. Keep their natural shape available to tops that display it.
            int[]? without=null;
            bool skin=src.MatNames[BitConverter.ToUInt16(bytes,h+8)].Contains("b0001",StringComparison.OrdinalIgnoreCase);
            if(!skin&&waist is >=0 and <32)
            {
                int begin=BitConverter.ToUInt16(bytes,h+10),count=BitConverter.ToUInt16(bytes,h+12);
                for(int j=begin;j<begin+count;j++)
                {
                    int s=src.SubmeshStart+16*j;
                    if((BitConverter.ToUInt32(bytes,s+8)&(1u<<waist))==0)continue;
                    int offset=BitConverter.ToInt32(bytes,s)-first,length=BitConverter.ToInt32(bytes,s+4);
                    // The zeroed triangles contribute no intersections to Section.
                    without??=(int[])faces.Clone();
                    Array.Clear(without,offset,length);
                }
            }
            list.Add(new(p,faces,start,stride,f,m,skin,without));
        }
        return list.ToArray();
    }
    static float Cross(Vector2 a,Vector2 b)=>a.X*b.Y-a.Y*b.X;
    static float[] Section(IEnumerable<Draw> draws,float waist,float step)
    {
        var result=new float[Count];
        Span<Vector2> line=stackalloc Vector2[2];
        foreach(var draw in draws)
        for(int j=0;j<draw.Faces.Length;j+=3)
        {
            var a=draw.P[draw.Faces[j]];var b=draw.P[draw.Faces[j+1]];var c=draw.P[draw.Faces[j+2]];
            int lo=Math.Max(0,(int)MathF.Ceiling((waist-Math.Max(a.Y,Math.Max(b.Y,c.Y)))/step));
            int hi=Math.Min(Rows-1,(int)MathF.Floor((waist-Math.Min(a.Y,Math.Min(b.Y,c.Y)))/step));
            for(int row=lo;row<=hi;row++)
            {
                var y=waist-row*step;int n=0;
                for(int k=0;k<3;k++)
                {
                    var p=k==0?a:k==1?b:c;var q=k==0?b:k==1?c:a;
                    if((p.Y<y)==(q.Y<y))continue;
                    var point=Vector3.Lerp(p,q,(y-p.Y)/(q.Y-p.Y));
                    line[n++]=new(point.X,point.Z);
                }
                if(n!=2)continue;
                var edge=line[1]-line[0];
                for(int col=0;col<Rays;col++)
                {
                    var dir=Directions[col];float den=Cross(dir,edge);
                    if(Math.Abs(den)<1e-6f)continue;
                    float u=Cross(line[0],dir)/den;
                    if(u<0||u>1)continue;
                    float r=Cross(line[0],edge)/den;
                    int index=row*Rays+col;
                    if(r>result[index]&&r<waist*.37f)result[index]=r;
                }
            }
        }
        return result;
    }
    // Below the waist a long trailing panel can hang well outside a complete
    // skirt. Keep its natural drape when the expanded skirt still fits inside.
    static HashSet<Vector3> FreePanels(Draw[] cloth,float waist,float step,Func<Vector3,Vector3> move)
    {
        var free=new HashSet<Vector3>();
        var keys=new Dictionary<Vector3,int>();
        var parent=new List<int>();
        int Root(int i)
        {
            while(parent[i]!=i)i=parent[i]=parent[parent[i]];
            return i;
        }
        int Id(Vector3 p)
        {
            if(p.Y>waist+step*4)return -1;
            var key=Vector3.Round(p*100);
            if(keys.TryGetValue(key,out var id))return id;
            keys.Add(key,parent.Count);
            parent.Add(parent.Count);
            return parent.Count-1;
        }
        foreach(var draw in cloth)
        {
            var ids=draw.P.Select(Id).ToArray();
            for(int j=0;j<draw.Faces.Length;j+=3)
            for(int k=0;k<3;k++)
            {
                int a=ids[draw.Faces[j+k]],b=ids[draw.Faces[j+(k+1)%3]];
                if(a>=0&&b>=0)parent[Root(a)]=Root(b);
            }
        }
        var groups=keys.GroupBy(e=>Root(e.Value)).Select(g=>g.Select(e=>e.Key/100).ToArray()).ToArray();
        foreach(var group in groups)
        {
            if(group.Length<3 || group.Max(p=>p.Y)<waist || group.Min(p=>p.Y)>waist-Rows*step)continue;
            var dir=Vector2.Zero;
            foreach(var p in group)dir+=new Vector2(p.X,p.Z);
            if(dir.LengthSquared()<1)continue;
            dir=Vector2.Normalize(dir);
            if(group.Any(p=>Vector2.Dot(dir,new(p.X,p.Z))<.8f*new Vector2(p.X,p.Z).Length()))continue;
            var part=group.Select(p=>Vector3.Round(p*100)).ToHashSet();
            var inner=cloth.Select(d=>d with {P=d.P.Select(move).ToArray(),
                Faces=d.Faces.Chunk(3).Where(f=>!f.Any(i=>part.Contains(Vector3.Round(d.P[i]*100)))).SelectMany(f=>f).ToArray()});
            var shell=Section(inner,waist,step);
            bool Covered(Vector3 p)
            {
                int row=(int)MathF.Round((waist-p.Y)/step);
                if(row<1||row>=Rows)return true;
                int col=(int)MathF.Round(MathF.Atan2(p.Z,p.X)*Rays/MathF.Tau+Rays)%Rays;
                float r=shell[row*Rays+col];
                return r>0&&r+4<new Vector2(p.X,p.Z).Length();
            }
            if(group.All(Covered))free.UnionWith(part);
        }
        return free;
    }


    public sealed record Result(string Profile,byte[]? Clearance)
    {
        public string? CoveredWaist {get; init;}
        public byte[]? Natural {get; init;}
    }
    // An equipped lower item can still be present in the wardrobe when
    // the top owns the legs. Expanding that top would move its trousers
    // or boots away from their own skin, with no second layer to clear.
    public static bool CanLayerOverLegs(JsonElement result) =>
        !result.TryGetProperty("connections",out var slots) ||
        slots.ValueKind!=JsonValueKind.Object ||
        !slots.TryGetProperty("embedded",out var embedded) ||
        embedded.ValueKind!=JsonValueKind.Array ||
        !embedded.EnumerateArray().Any(slot=>slot.ValueKind==JsonValueKind.String && slot.ValueEquals("_dwn"));

    static byte[] Pack(params float[][] fields)=>fields.SelectMany(f=>f.Select(v=>(byte)Math.Clamp(MathF.Round(v),0,255))).ToArray();

    // The closed front carries a separate, body-derived thigh allowance
    // even with no lower garment. An open front can swing around the legs.
    public static Result ForOutfit(byte[] stock,byte[] fit,byte[] vanillaLegs,byte[] targetLegs,bool top,JsonElement report)
    {
        bool overLegs=top && CanLayerOverLegs(report);
        bool skirt=overLegs && report.TryGetProperty("materialOrder",out var order) &&
            order.ValueKind==JsonValueKind.Object && order.TryGetProperty("waistPanel",out var panel) &&
            panel.ValueKind==JsonValueKind.Object && panel.TryGetProperty("continuousFront",out var front) &&
            front.ValueKind==JsonValueKind.True && panel.TryGetProperty("finalPeak",out var peak) && peak.GetDouble()>0;
        return Build(stock,fit,vanillaLegs,targetLegs,overLegs,skirt);
    }

    public static Result Calculate(byte[] stock,byte[] fit,byte[] vanillaLegs,byte[] targetLegs,bool top)
        =>Build(stock,fit,vanillaLegs,targetLegs,top,false);

    static Result Build(byte[] stock,byte[] fit,byte[] vanillaLegs,byte[] targetLegs,bool top,bool skirt)
    {
        var body=Read(targetLegs)[0];var vanilla=Read(vanillaLegs);
        float y=body.P.Max(p=>p.Y),sy=vanilla.SelectMany(d=>d.P).Max(p=>p.Y);
        float step=y/84,sourceStep=sy/84;
        var draws=Read(fit);
        var cloth=draws.Where(d=>!d.Skin).ToArray();
        var source=Read(stock).Where(d=>!d.Skin).ToArray();
        var original=Section(source,sy,sourceStep);
        var natural=Section(cloth,y,step);
        string profile=Convert.ToBase64String(Pack(original,natural));
        if(!top)
        {
            if(!cloth.Any(d=>d.WithoutWaist!=null)&&!source.Any(d=>d.WithoutWaist!=null))return new(profile,null);
            static Draw Visible(Draw d)=>d.WithoutWaist==null?d:d with {Faces=d.WithoutWaist};
            // BodyHideWaist removes entire tagged submeshes. A panel hanging
            // below the waistband cannot request extra room while hidden.
            // Re-slice both meshes so a visible layer underneath still counts.
            var covered=Convert.ToBase64String(Pack(Section(source.Select(Visible),sy,sourceStep),
                Section(cloth.Select(Visible),y,step)));
            return new(profile,null){CoveredWaist=covered==profile?null:covered};
        }
        if(!natural.Skip(4*Rays).Any(x=>x>0))return new(profile,null);
        var oldBody=Section(vanilla,sy,sourceStep);
        var newBody=Section([body],y,step);
        var field=new float[Count];
        // Preserve the source garment's stand-off. Propagate room at the
        // seat down the hanging sheet instead of tucking under the seat.
        for(int i=0;i<Count;i++)
        {
            if(original[i]==0||natural[i]==0||oldBody[i]==0||newBody[i]==0)continue;
            float gap=original[i]-oldBody[i];
            if(gap<2)continue;
            field[i]=Math.Clamp(newBody[i]+gap+ClearanceMarginMm-natural[i],0,32);
        }
        for(int i=Rays;i<Count;i++)field[i]=Math.Max(field[i],field[i-Rays]-.45f);
        for(int pass=0;pass<22;pass++)
        {
            var tmp=new float[Count];
            for(int i=0;i<Count;i++)
            {
                int left=i%Rays==0?i+Rays-1:i-1,right=i%Rays==Rays-1?i-Rays+1:i+1;
                tmp[i]=(field[i]*2+field[left]+field[right]+field[i<Rays?i:i-Rays]+field[i>=Count-Rays?i:i+Rays])/6;
            }
            field=tmp;
        }
        if(field.Max()<1)return new(profile,null);
        // The two fits share a lower envelope. Only the alternate needs room
        // for the waistband. Do not propagate its minimum into the base fit.
        var thigh=skirt ? (float[])field.Clone() : null;
        // Ease the alternate over the height occupied by an underlying waistband.
        for(int i=0;i<Count;i++)
        {
            int row=i/Rays;
            if(row>=10)break;
            field[i]=float.Lerp(field[i],Math.Max(field[i],3f*ClearanceMarginMm),Ramp((10f-row)/7f));
        }
        static float Ramp(float v){v=Math.Clamp(v,0,1);return v*v*(3-2*v);}
        // Taper the same field into the shared anchors on both sides of a
        // material split. A hard pin creates a crease one triangle away.
        float reach=4*step,limit=reach*reach;
        var skin=draws.Where(d=>d.Skin).SelectMany(d=>d.P).Where(p=>p.Y<y+4*step+reach);
        var pinned=skin.Select(p=>Vector3.Round(p*100)).ToHashSet();
        pinned.IntersectWith(cloth.SelectMany(d=>d.P).Select(p=>Vector3.Round(p*100)));
        var anchors=pinned.Select(p=>p/100).ToArray();
        Vector3 Move(Vector3 p,float[] displacement,bool forThighs)
        {
            float row=(y-p.Y)/step;
            var dir=new Vector2(p.X,p.Z);float r=dir.Length();
            if(row<=-4f||r<1||r>=y*.31f)return p;
            float theta=MathF.Atan2(p.Z,p.X)*Rays/MathF.Tau+Rays;
            int col=(int)theta%Rays;float u=theta-MathF.Floor(theta);
            float At(int j)=>displacement[j*Rays+col]*(1-u)+displacement[j*Rays+(col+1)%Rays]*u;
            float sample=Math.Clamp(row,0,Rows-1);int k=(int)sample;
            float d=float.Lerp(At(k),At(Math.Min(k+1,Rows-1)),sample-k)*Ramp((row+4f)/5.5f);
            // Preserve the fitted front at the waist. Blend into the original
            // leg stand-off over the hip, in the same body-relative rows.
            if(skirt)
            {
                float swing=Ramp((row-2f)/7f);
                if(forThighs)d*=swing;
                // A closed front spans both thighs. Reserve the movement
                // margin for forward leg swing in either equip state.
                d+=ClearanceMarginMm*swing*Ramp(p.Z/(8*step));
            }
            d=d*Ramp((.31f*y-r)/65)*Ramp(r/75);
            float nearest=limit;
            foreach(var anchor in anchors)nearest=Math.Min(nearest,Vector3.DistanceSquared(p,anchor));
            if(nearest<limit)d*=Ramp(MathF.Sqrt(nearest)/reach);
            return p+new Vector3(p.X,0,p.Z)*(d/r);
        }
        var layout=SecondSkinWriter.Parse(fit);
        var result=Displace(fit,layout,cloth,pinned,y,step,p=>Move(p,field,false));
        if(result==null)return new(profile,null);
        var alternate=Section(Read(result).Where(d=>!d.Skin),y,step);
        byte[]? baseFit=null;
        if(thigh!=null)
        {
            baseFit=Displace(fit,layout,cloth,pinned,y,step,p=>Move(p,thigh,true));
            if(baseFit!=null)natural=Section(Read(baseFit).Where(d=>!d.Skin),y,step);
        }
        return new(Convert.ToBase64String(Pack(original,natural,alternate)),result){Natural=baseFit};
    }

    static byte[]? Displace(byte[] fit,SecondSkinWriter.Source layout,Draw[] cloth,HashSet<Vector3> anchors,
        float y,float step,Func<Vector3,Vector3> move)
    {
        var components=new float[4];
        var result=(byte[])fit.Clone();
        // Skin must remain identical in both options, including shared joins.
        var pinned=FreePanels(cloth,y,step,move);
        pinned.UnionWith(anchors);
        foreach(var draw in cloth)
        {
            var moved=draw.P.Select(move).ToArray();
            for(int i=0;i<moved.Length;i++)
                if(pinned.Contains(Vector3.Round(draw.P[i]*100)))moved[i]=draw.P[i];
            Vector3 Normal(Vector3[] points,int i)
            {
                var a=points[draw.Faces[i]];
                return Vector3.Cross(points[draw.Faces[i+1]]-a,points[draw.Faces[i+2]]-a);
            }
            for(int j=0;j<draw.Faces.Length;j+=3)
            {
                var before=Normal(draw.P,j);var after=Normal(moved,j);
                float dot=Vector3.Dot(before,after);
                // A sharp crease at a fixed join is already visible well
                // before the triangle turns inside out. Ignore numeric slivers.
                if(dot<0 || (before.LengthSquared()>4e-8f &&
                    dot<0.819152f*before.Length()*after.Length()))return null;
            }
            for(int j=0;j<moved.Length;j++)
            {
                if(moved[j]==draw.P[j])continue;
                // Transport the authored frame through the same continuous
                // displacement field, preserving UV splits and handedness.
                var p=draw.P[j];
                var dx=move(p+Vector3.UnitX*.5f)-move(p-Vector3.UnitX*.5f);
                var dy=move(p+Vector3.UnitY*.5f)-move(p-Vector3.UnitY*.5f);
                var dz=move(p+Vector3.UnitZ*.5f)-move(p-Vector3.UnitZ*.5f);
                var jacobian=new Matrix4x4(dx.X,dx.Y,dx.Z,0,dy.X,dy.Y,dy.Z,0,dz.X,dz.Y,dz.Z,0,0,0,0,1);
                if(jacobian.GetDeterminant()<=0||!Matrix4x4.Invert(jacobian,out var inverse))return null;
                int h=layout.MeshStart+36*draw.Mesh;
                foreach(var f in layout.Decls[draw.Mesh])
                {
                    if(f.Usage is not (3 or 6))continue;
                    int at=layout.Vb+BitConverter.ToInt32(fit,h+20+4*f.Stream)+j*fit[h+32+f.Stream]+f.Offset;
                    SecondSkinWriter.ReadTyped(fit,at,f.Type,components);
                    var axis=new Vector3(components[0],components[1],components[2]);
                    if(f.Type==8)axis=axis*2-Vector3.One;
                    if(axis.LengthSquared()<1e-6f)continue;
                    axis=Vector3.Normalize(Vector3.TransformNormal(axis,f.Usage==3?Matrix4x4.Transpose(inverse):jacobian));
                    SecondSkinWriter.WriteNormal(result,at,f.Type,axis.X,axis.Y,axis.Z);
                }
                var v=moved[j]/1000;
                SecondSkinWriter.WriteXYZ(result,draw.Offset+draw.Stride*j,draw.Field.Type,v.X,v.Y,v.Z);
            }
        }
        return result;
    }
    public static bool Needed(string? top,string? lower)
    {
        if(top?.Length!=AlternateProfileLength||lower?.Length!=((Count*2+2)/3)*4)return false;
        Span<byte> a=stackalloc byte[Count*3],b=stackalloc byte[Count*2];
        if(!Convert.TryFromBase64String(top,a,out int n)||n!=a.Length||
           !Convert.TryFromBase64String(lower,b,out int m)||m!=b.Length)return false;
        int improved=0;
        for(int i=0;i<Count;i++)
        {
            if(a[i]==0||b[i]==0||a[Count+i]==0||b[Count+i]==0)continue;
            int gap=a[i]-b[i],now=a[Count+i]-b[Count+i],extra=a[Count*2+i]-a[Count+i];
            // A return inside the waistband is intentional in the source.
            if(i<WaistRows*Rays&&gap<=0)continue;
            // Include tight positive gaps where movement can consume the margin.
            if(now<Math.Min((int)ClearanceMarginMm,gap)&&extra>=2&&++improved>=3)return true;
        }
        return false;
    }
}
