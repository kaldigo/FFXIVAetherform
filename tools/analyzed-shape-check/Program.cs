using System.Numerics;using Aetherform.Geometry;
void Near(Vector3 a,Vector3 b){if(Vector3.Distance(a,b)>.002f)throw new Exception($"Shape deformation mismatch: {a} vs {b}");}
Vector3[] triangle=[new(0,0,0),new(10,0,0),new(0,12,0)];Vector3 point=new(3,4,7);var rotation=Quaternion.CreateFromYawPitchRoll(.7f,-.3f,.4f);Vector3 translation=new(25,80,-3);Vector3 Transform(Vector3 p)=>2*Vector3.Transform(p,rotation)+translation;
Near(AnalyzedShapeTransfer.Map(point,triangle,triangle),point);Near(AnalyzedShapeTransfer.Map(point,triangle,triangle.Select(Transform).ToArray()),Transform(point));
Vector3 Shear(Vector3 p)=>new(p.X+2*p.Y,p.Y,p.Z);Near(AnalyzedShapeTransfer.Map(point,triangle,triangle.Select(Shear).ToArray()),Shear(point));
Vector3[] rest=[..triangle,point];double[]?[] fitted=[..triangle.Select(p=>{var q=Transform(p);return new[]{(double)q.X,q.Y,q.Z};}),null];int count=AnalyzedShapeTransfer.Fill(rest,[0,1,2],fitted,[(0,3),(1,3),(2,3)]);if(count!=1)throw new Exception("Shared shape replacement was not unified");Near(new((float)fitted[3]![0],(float)fitted[3]![1],(float)fitted[3]![2]),Transform(point));
var kept=fitted[3];if(AnalyzedShapeTransfer.Fill(rest,[0,1,2],fitted,[(0,3)])!=0||!ReferenceEquals(kept,fitted[3]))throw new Exception("Existing analyzed position was overwritten");
Vector3[] line=[Vector3.Zero,Vector3.UnitX,2*Vector3.UnitX];Near(AnalyzedShapeTransfer.Map(Vector3.UnitY,line,line.Select(p=>p+translation).ToArray()),Vector3.UnitY+translation);
Near(AnalyzedShapeTransfer.Map(point,[Vector3.Zero,Vector3.Zero,Vector3.Zero],[translation,translation,translation]),point+translation);
bool rejected=false;try{AnalyzedShapeTransfer.Fill(rest,[0,1,2],[null,fitted[1],fitted[2],null],[(0,3)]);}catch(InvalidDataException){rejected=true;}if(!rejected)throw new Exception("Missing analyzed source silently accepted");
Console.WriteLine("Analyzed shape transfer: identity, rotation/scale, shear, shared replacements, preserved targets, degenerate frames and missing-input rejection passed.");
