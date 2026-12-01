using System.Numerics;
using System.Reflection;
using System.Runtime.Loader;

string library=Path.GetFullPath(args[0]);
AssemblyLoadContext.Default.Resolving+=(_,name)=>
{
    foreach(string dir in new[]{library,Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData),"XIVLauncher/addon/Hooks/dev")})
    {string p=Path.Combine(dir,name.Name+".dll");if(File.Exists(p))return AssemblyLoadContext.Default.LoadFromAssemblyPath(p);}
    return null;
};
const BindingFlags flags=BindingFlags.NonPublic|BindingFlags.Instance;
var type=Assembly.LoadFrom(Path.Combine(library,"Proteus.Refit.dll")).GetType("Aetherform.Geometry.MorphClearance",true)!;
Vector3[] Plane(float z)=>[new(-100,-100,z),new(100,-100,z),new(100,100,z),new(-100,-100,z),new(100,100,z),new(-100,100,z)];
object Make(Vector3[] a,Vector3[] b)=>Activator.CreateInstance(type,flags,null,[a,b],null)!;
Vector3 Preserve(object solver,Vector3 a,Vector3 b)=>(Vector3)type.GetMethod("Preserve",flags)!.Invoke(solver,[a,b])!;
void Check(string label,Vector3 actual,Vector3 expected)
{if(Vector3.Distance(actual,expected)>.002f)throw new Exception($"{label}: {actual} != {expected}");Console.WriteLine(label+": passed");}
var translated=Make(Plane(0),Plane(10));
Check("restore lost gap after body expansion",Preserve(translated,new(0,0,2),new(0,0,9)),new(0,0,12));
Check("retain existing larger gap",Preserve(translated,new(0,0,2),new(0,0,15)),new(0,0,15));
Check("retain authored inset",Preserve(translated,new(0,0,-2),new(0,0,8)),new(0,0,8));
Check("retain contact",Preserve(translated,Vector3.Zero,new(0,0,10)),new(0,0,10));
var rotation=Matrix4x4.CreateRotationY(MathF.PI/2);
var rotated=Make(Plane(0),Plane(0).Select(p=>Vector3.Transform(p,rotation)).ToArray());
Check("follow target outward direction",Preserve(rotated,new(0,0,3),new(-1,12,0)),new(3,12,0));
Check("identity mapping",Preserve(Make(Plane(0),Plane(0)),new(15,12,3),new(15,12,3)),new(15,12,3));
